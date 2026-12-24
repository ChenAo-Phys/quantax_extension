r"""
Minimisation of the exact energy of a mean-field state by a preconditioned L-BFGS.

The occupied orbitals :math:`\phi_i` of a state change by mixing the empty ones
:math:`\phi_a` into them, :math:`\phi_i \to \phi_i + \sum_a X_{ai} \phi_a`. With the
effective one-body matrix :math:`h = \partial E / \partial P` of the projector
:math:`P` on the occupied orbitals, whose blocks between the occupied and between the
empty orbitals are diagonal with the energies :math:`\epsilon`, the energy is

.. math::

    E(X) = E(0) + 2 \mathrm{Re} \sum_{ai} h_{ai}^* X_{ai}
    + \sum_{ai} (\epsilon_a - \epsilon_i) |X_{ai}|^2 + ...

up to the second-order change of the energy by the change of :math:`h`. The inverse
:math:`1 / 2 (\epsilon_a - \epsilon_i)` of the diagonal is the initial inverse Hessian
of the L-BFGS, which learns the rest from the last steps. The energy differences range
from the gap to the bandwidth, which is what makes plain gradient descent slow.

For a determinant, :math:`P` projects on the orbitals of the model. A paired state is a
determinant in the Nambu space, with the orbitals :math:`(F, 1)^T`, and
:math:`\epsilon` are its quasi-particle energies. Its pairing matrix ``F`` diverges when
a mode is fully occupied, e.g. in a state without pairing, although nothing special
happens to the state there. The L-BFGS therefore doesn't work with ``F`` but with the
rotation from a reference state, see `_Chart`. The reference is replaced when the state
is far from it.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Callable, NamedTuple
import math
import warnings
import numpy as np
import jax
import jax.numpy as jnp
import jax.flatten_util as jfu
import equinox as eqx
from .density import det_projector, _hc
from .wick import WickTerms

if TYPE_CHECKING:
    from .state import MeanFieldFermionState

# number of steps the L-BFGS remembers
_MEMORY = 10
# The orbital energies are computed again after so many steps, and more often at the
# beginning, where the orbitals change the most.
_REFRESH = 20
_FIRST_REFRESH = (5, 10)
# lower bound of the energy differences, relative to the largest one: they can be small
# or negative far from the minimum
_MIN_DIFFERENCE = 0.015
# line search: sufficient decrease, reduction of the step and number of trials
_ARMIJO, _BACKTRACK, _MAX_TRIALS = 1e-4, 0.4, 12
# number of successive steps without a decrease beyond rounding errors
_MAX_STALLED = 5
# A stop by such steps is a convergence if the distance to the minimum is estimated to
# be below this multiple of the rounding error of the energy.
_ROUNDING = 250
# The L-BFGS starts again from a new reference state if a singular value of the orbitals
# or its inverse is above this value. All of them are 1 at the reference.
_MAX_ROTATION = 3.0
# The entries of a pairing matrix are kept below about the inverse of this angle, which
# is given in units of the square root of the machine precision.
_MIN_ANGLE = 3.0


class MinimizeResult(NamedTuple):
    """The result of `MeanFieldFermionState.minimize`."""

    #: The energies before the first step and after every step.
    energies: np.ndarray
    #: The number of steps.
    nsteps: int
    #: Whether the energy reached a minimum, within ``tol`` or the rounding errors.
    converged: bool


class _Chart(NamedTuple):
    r"""
    The coordinates y of the L-BFGS around a reference state. They are parameters of the
    model, and M(y) are its matrices, see `MeanFieldFermionState._matrices`.

    For a determinant, the orbitals are :math:`W = C_o + M(y)`, where the columns of
    :math:`C_o = U (U^\dagger U)^{-1/2}` are the orthonormal orbitals of the reference.
    For a paired state, :math:`W = C_o + C_e M(y)`, where the columns of :math:`C_o` and
    :math:`C_e` are orthonormal occupied and empty orbitals in the Nambu space,

    .. math::

        C_o = \begin{pmatrix} F \\ 1 \end{pmatrix} (1 + F^\dagger F)^{-1/2}, \qquad
        C_e = \begin{pmatrix} 1 \\ -F^\dagger \end{pmatrix} (1 + F F^\dagger)^{-1/2}.

    With this choice, M(y) has the same symmetries as the matrices of the model: the
    translations by the sublattice, and the antisymmetry of a general pairing matrix.
    """

    #: the orbitals W of the reference, one matrix per block
    base: tuple[jax.Array, ...]
    #: ``C_e`` of a paired state
    frame: jax.Array | None


class _Rotations(NamedTuple):
    """The orbital rotations X of a state: they change M(y) by ``left @ X @ right``."""

    left: jax.Array
    right: jax.Array
    #: the inverse of the diagonal of the Hessian in X
    inv_hessian: jax.Array


class _Carry(NamedTuple):
    #: the coordinates y, the gradient in y and the energy
    x: jax.Array
    grad: jax.Array
    energy: jax.Array
    #: The differences of the coordinates and gradients of the last steps, and the
    #: inverses of their products; the step n is at n % _MEMORY.
    dx: jax.Array
    dgrad: jax.Array
    inv_dot: jax.Array
    nstored: jax.Array
    #: Successive steps without a decrease of the energy.
    stalled: jax.Array
    #: Whether to stop, and whether the energy is converged.
    done: jax.Array
    converged: jax.Array


def _dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """The real inner product, for which complex numbers are pairs of real ones."""
    return jnp.vdot(a, b).real


class _Problem(eqx.Module):
    """The energy of a mean-field state as a function of its flat parameters."""

    cls: type[MeanFieldFermionState] = eqx.field(static=True)
    #: the function from the flat to the structured parameters
    unravel: Callable = eqx.field(static=True)
    #: the model without its parameters
    static: Any
    terms: tuple[WickTerms, ...]

    def matrices(self, x: jax.Array) -> tuple[jax.Array, ...]:
        """The matrices of the model, linear in the parameters x."""
        return self.cls._matrices(eqx.combine(self.unravel(x), self.static))

    def project(self, x: jax.Array, matrices: tuple[jax.Array, ...]) -> jax.Array:
        """The parameters of the given matrices, the inverse of `matrices`. This is the
        adjoint of the linear map divided by ``copies``, the number of times that a
        parameter appears in the matrices. Only the type of ``x`` matters."""
        transpose = jax.vjp(self.matrices, x)[1]
        return transpose(tuple(m.conj() for m in matrices))[0].conj() / self.copies(x)

    def copies(self, x: jax.Array) -> float:
        out = jax.eval_shape(self.matrices, x)
        copies = sum(m.size for m in out) / x.size
        if jnp.iscomplexobj(out[0]) and not jnp.iscomplexobj(x):
            # a real parameter is half an entry of a complex matrix
            copies *= 2
        return copies

    def orbitals(self, chart: _Chart, y: jax.Array) -> tuple[jax.Array, ...]:
        M = self.matrices(y)
        if chart.frame is not None:
            M = tuple(chart.frame @ m for m in M)
        return tuple(b + m for b, m in zip(chart.base, M))

    def energy(self, projectors: tuple[jax.Array, ...]) -> jax.Array:
        rho = self.cls._rho_from_projectors(*projectors)
        return self.cls._expectation_from_rho(rho, self.terms).real

    def value_and_grad(
        self, chart: _Chart, y: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """The energy and its gradient g in the coordinates y, dE = Re(g^+ dy)."""

        def energy(y):
            return self.energy(tuple(map(det_projector, self.orbitals(chart, y))))

        e, g = jax.value_and_grad(energy)(y)
        return e, g.conj()


def _reference(problem: _Problem, x: jax.Array) -> _Chart:
    """The chart around the state with the parameters ``x``."""
    matrices = problem.matrices(x)
    if not problem.cls.is_paired():
        svds = [jnp.linalg.svd(U, full_matrices=False) for U in matrices]
        base = [U @ (_hc(vh) / s) @ vh for U, (_, s, vh) in zip(matrices, svds)]
        return _Chart(tuple(base), None)

    # F = u tan(theta) v^+; its singular values can differ by many orders of magnitude
    u, tan, vh = jnp.linalg.svd(matrices[0])
    cos = 1 / jnp.hypot(1, tan)
    sin = tan * cos
    v = _hc(vh)
    occupied = jnp.concatenate([(u * sin) @ vh, (v * cos) @ vh])
    empty = jnp.concatenate([(u * cos) @ _hc(u), -(v * sin) @ _hc(u)])
    return _Chart((occupied,), empty)


@eqx.filter_jit
def _parameters(
    problem: _Problem, chart: _Chart, y: jax.Array, x0: jax.Array
) -> jax.Array:
    """
    The parameters of the state with the coordinates ``y``.

    A paired state with fully occupied modes has an infinite F, and an F above the
    inverse of the rounding errors doesn't determine the state any more. The state is
    then rotated by a small angle, see ``_MIN_ANGLE``, in the direction of the initial
    parameters ``x0``, which have the symmetries of the model. This changes the energy
    at the minimum by the square of the angle.
    """
    if chart.frame is None:
        return problem.project(y, problem.orbitals(chart, y))

    def pairing(y):
        V, U = jnp.split(problem.orbitals(chart, y)[0], 2)
        return jnp.linalg.solve(U.T, V.T).T

    F = pairing(y)
    angle = _MIN_ANGLE * math.sqrt(jnp.finfo(y.dtype).eps)
    is_large = ~(jnp.max(jnp.abs(F)) < 0.1 / angle)  # also if it is not finite
    direction = x0 / jnp.linalg.norm(problem.matrices(x0)[0], ord=2)
    F = jax.lax.cond(is_large, lambda: pairing(y + angle * direction), lambda: F)
    return problem.project(y, (F,))


def _orbital_rotations(
    problem: _Problem, chart: _Chart, y: jax.Array
) -> tuple[list[_Rotations], jax.Array]:
    """The orbital rotations of every matrix of the model at the state ``y``, and the
    range of the orbital energies."""
    orbitals = problem.orbitals(chart, y)
    projectors = tuple(map(det_projector, orbitals))
    out, widths = [], []
    for P, W, g in zip(projectors, orbitals, jax.grad(problem.energy)(projectors)):
        # dE = tr(h dP) for Hermitian dP
        h = (g.T + g.conj()) / 2
        # The eigenvectors of the blocks of h between the occupied and between the
        # empty orbitals. The shift moves all empty ones above the occupied ones.
        shift = 1 + 4 * jnp.max(jnp.sum(jnp.abs(h), axis=1))
        hP = h @ P
        blocks = h - hP - _hc(hP) + 2 * P @ hP
        blocks = blocks + shift * (jnp.eye(P.shape[0], dtype=P.dtype) - P)
        e, v = jnp.linalg.eigh((blocks + _hc(blocks)) / 2)
        nocc = W.shape[1]
        occupied, empty = v[:, :nocc], v[:, nocc:]
        e_occ, e_empty = e[:nocc], e[nocc:] - shift
        # All of these energies can be equal in a symmetric state. The root mean square
        # of the eigenvalues of h is the energy scale then.
        width = jnp.ptp(jnp.append(e_occ, e_empty))
        width = jnp.maximum(width, jnp.linalg.norm(h) / math.sqrt(P.shape[0]))
        width = jnp.maximum(width, jnp.finfo(width.dtype).tiny)
        diff = jnp.maximum(e_empty[:, None] - e_occ, _MIN_DIFFERENCE * width)
        # W changes by empty @ X @ right, up to a change within the occupied space
        left = empty
        if chart.frame is not None:
            left = jnp.linalg.inv(_hc(empty) @ chart.frame)
        out.append(_Rotations(left, _hc(occupied) @ W, 1 / (2 * diff)))
        widths.append(width)
    return out, jnp.max(jnp.asarray(widths))


def _initial_inverse_hessian(
    problem: _Problem, chart: _Chart, y: jax.Array
) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    r"""
    The approximate inverse Hessian at the coordinates ``y``, as a function that applies
    it to a vector, and the range of the orbital energies. The matrix is :math:`J D J^\dagger`, where J maps the orbital rotations X to
    the coordinates and D is ``inv_hessian``. It is exact at the minimum of a one-body
    Hamiltonian.
    """
    rotations, width = _orbital_rotations(problem, chart, y)

    def apply(q):
        out = []
        for (left, right, inv_hessian), G in zip(rotations, problem.matrices(q)):
            X = inv_hessian * (_hc(left) @ G @ _hc(right))
            out.append(left @ X @ right)
        # J^+ also has a factor 1 / copies
        return problem.project(q, tuple(out)) / problem.copies(q)

    return apply, width


@eqx.filter_jit
def _start(problem: _Problem, x: jax.Array) -> tuple[_Chart, _Carry]:
    """The chart around the parameters ``x``, and the L-BFGS there without any
    history."""
    chart = _reference(problem, x)
    y = jnp.zeros_like(x)
    energy, grad = problem.value_and_grad(chart, y)
    history = jnp.zeros((_MEMORY, x.size), x.dtype)
    zero, false = jnp.zeros((), jnp.int32), jnp.asarray(False)
    carry = _Carry(
        x=y,
        grad=grad,
        energy=energy,
        dx=history,
        dgrad=history,
        inv_dot=jnp.zeros(_MEMORY, energy.dtype),
        nstored=zero,
        stalled=zero,
        done=false,
        converged=false,
    )
    return chart, carry


@eqx.filter_jit
def _lbfgs_steps(
    problem: _Problem,
    chart: _Chart,
    carry: _Carry,
    nsteps: jax.Array,
    tol: jax.Array,
) -> tuple[_Carry, jax.Array, jax.Array, jax.Array]:
    """
    At most ``nsteps <= _REFRESH`` steps with the orbital energies of the first state.
    Returns the state of the L-BFGS, the energies after the steps, the number of steps
    and the distance from the reference, to compare with ``_MAX_ROTATION``.
    """
    eps = jnp.finfo(carry.x.dtype).eps
    precondition, width = _initial_inverse_hessian(problem, chart, carry.x)

    def descent_direction(c: _Carry):
        """The two-loop recursion of the L-BFGS."""
        first = jnp.maximum(c.nstored - _MEMORY, 0)

        def newest_to_oldest(i, val):
            q, alpha = val
            n = c.nstored - 1 - i
            j = n % _MEMORY
            a = jnp.where(n >= first, c.inv_dot[j] * _dot(c.dx[j], q), 0)
            return q - a * c.dgrad[j], alpha.at[j].set(a)

        def oldest_to_newest(i, r):
            n = c.nstored - _MEMORY + i
            j = n % _MEMORY
            b = c.inv_dot[j] * _dot(c.dgrad[j], r)
            return r + jnp.where(n >= first, alpha[j] - b, 0) * c.dx[j]

        alpha = jnp.zeros_like(c.inv_dot)
        q, alpha = jax.lax.fori_loop(0, _MEMORY, newest_to_oldest, (c.grad, alpha))
        return -jax.lax.fori_loop(0, _MEMORY, oldest_to_newest, precondition(q))

    def step(c: _Carry) -> _Carry:
        direction = descent_direction(c)
        slope = _dot(c.grad, direction)
        # half of it is the distance to the minimum of the quadratic model
        distance = jnp.where(slope <= 0, -slope / 2, jnp.inf)
        rounding = 4 * eps * (jnp.abs(c.energy) + width)

        def trial(val):
            size, _, _, n = val
            size = jnp.where(n == 0, size, _BACKTRACK * size)
            e, g = problem.value_and_grad(chart, c.x + size * direction)
            return size, e, g, n + 1

        def accepted(size, e):
            return e <= c.energy + _ARMIJO * size * slope + rounding

        def rejected(val):
            size, e, _, n = val
            return (n == 0) | (~accepted(size, e) & (n < _MAX_TRIALS))

        one = jnp.ones_like(c.energy)
        val = (one, c.energy, c.grad, 0)
        size, energy, grad, _ = jax.lax.while_loop(rejected, trial, val)
        success = accepted(size, energy) & (slope < 0)

        dx, dgrad = size * direction, grad - c.grad
        dot = _dot(dx, dgrad)
        store = success & (dot > eps * jnp.sqrt(_dot(dx, dx) * _dot(dgrad, dgrad)))
        j = c.nstored % _MEMORY
        inv_dot = 1 / jnp.where(store, dot, 1)
        stalled = ~success | (c.energy - energy <= rounding)
        stalled = jnp.where(stalled, c.stalled + 1, 0)
        return _Carry(
            x=jnp.where(success, c.x + dx, c.x),
            grad=jnp.where(success, grad, c.grad),
            energy=jnp.where(success, energy, c.energy),
            dx=c.dx.at[j].set(jnp.where(store, dx, c.dx[j])),
            dgrad=c.dgrad.at[j].set(jnp.where(store, dgrad, c.dgrad[j])),
            inv_dot=c.inv_dot.at[j].set(jnp.where(store, inv_dot, c.inv_dot[j])),
            # a failed step starts again from the initial inverse Hessian
            nstored=jnp.where(success, c.nstored + store, 0),
            stalled=stalled,
            done=(distance < tol) | (stalled >= _MAX_STALLED),
            converged=distance < jnp.maximum(tol, _ROUNDING * rounding),
        )

    def body(val):
        c, energies, n = val
        c = step(c)
        return c, energies.at[n].set(c.energy), n + 1

    val = (carry, jnp.zeros(_REFRESH, carry.energy.dtype), jnp.asarray(0))
    carry, energies, n = jax.lax.while_loop(
        lambda val: ~val[0].done & (val[2] < nsteps), body, val
    )
    singular = [
        jnp.linalg.svd(W, compute_uv=False) for W in problem.orbitals(chart, carry.x)
    ]
    singular = jnp.concatenate(singular)
    rotation = jnp.maximum(jnp.max(singular), 1 / jnp.min(singular))
    return carry, energies, n, rotation


def minimize(
    cls: type[MeanFieldFermionState],
    model: Any,
    terms: tuple[WickTerms, ...],
    maxiter: int,
    tol: float,
) -> tuple[Any, MinimizeResult]:
    """Minimise the energy of ``model`` given by ``terms``, see
    `MeanFieldFermionState.minimize`. Returns the new model and the result."""
    params, static = eqx.partition(model, eqx.is_inexact_array)
    x0, unravel = jfu.ravel_pytree(params)
    problem = _Problem(cls, unravel, static, terms)
    chart, carry = _start(problem, x0)
    if not jnp.isfinite(carry.energy):
        raise ValueError("The energy of the initial mean-field state is not finite.")

    energies, nsteps = [np.asarray(carry.energy)[None]], 0
    while nsteps < maxiter and not carry.done:
        refresh = (nsteps // _REFRESH + 1) * _REFRESH
        end = min([n for n in _FIRST_REFRESH if n > nsteps] + [refresh, maxiter])
        carry, new, n, rotation = _lbfgs_steps(
            problem, chart, carry, jnp.asarray(end - nsteps), jnp.asarray(tol)
        )
        energies.append(np.asarray(new)[: int(n)])
        nsteps += int(n)
        if rotation > _MAX_ROTATION and not carry.done:
            chart, carry = _start(problem, _parameters(problem, chart, carry.x, x0))

    converged = bool(carry.converged)
    if not carry.done:
        warnings.warn(f"The mean-field energy did not converge in {maxiter} steps.")
    elif not converged:
        warnings.warn("The mean-field energy did not converge: the line search failed.")
    x = _parameters(problem, chart, carry.x, x0)
    result = MinimizeResult(np.concatenate(energies), nsteps, converged)
    return eqx.combine(unravel(x), static), result
