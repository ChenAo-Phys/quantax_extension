import numpy as np
import pytest
import quantax as qtx
from quantax.operator import Hubbard, number_u, number_d, create_u, annihilate_u
from quantax_extension import vafqmc as vaq


def test_parse_hubbard():
    lat = qtx.sites.Square(2, particle_type="spinful_fermion", Nparticles=(2, 2))
    N = lat.Nsites
    H = Hubbard(8.0, [1.0, 0.3], [1, 2])
    H = H - 0.5 * sum((number_u(i) + number_d(i) for i in range(N)), start=0)
    H = H + 0.2 * annihilate_u(0) @ create_u(0)
    T = vaq.parse_hubbard(H)
    assert np.allclose(T.U, 8.0)
    assert np.allclose(T.K, T.K.T)
    assert np.allclose(np.diag(T.K)[1:], -0.5) and np.isclose(T.K[0, 0], -0.7)
    assert np.isclose(T.const, 0.2)
    pairs, signs = lat.get_neighbor(1, return_sign=True)
    for (i, j), s in zip(pairs, signs):
        assert np.isclose(T.K[i, j], -s) and np.isclose(T.K[i + N, j + N], -s)
    assert np.allclose(T.K[:N, N:], 0)


def test_rejects_unsupported_hamiltonians():
    lat = qtx.sites.Chain(4, particle_type="spinful_fermion", Nparticles=(2, 2))
    n = lambda i: number_u(i) + number_d(i)
    with pytest.raises(NotImplementedError, match="on-site"):
        vaq.parse_hubbard(Hubbard(4.0) + 1.0 * n(0) @ n(1))
    with pytest.raises(NotImplementedError, match="repulsive"):
        vaq.parse_hubbard(Hubbard(-4.0))
    with pytest.raises(NotImplementedError, match="not part of a Hubbard"):
        vaq.parse_hubbard(Hubbard(4.0) + create_u(0) @ create_u(1))
    # complex hoppings along the bonds are the twisted boundary conditions of
    # quantax, which are an input of the model here
    with pytest.raises(NotImplementedError, match="angles as `twist` of `VAFQMC`"):
        vaq.parse_hubbard(Hubbard(4.0, np.exp(0.3j), [[1]]))


@pytest.mark.parametrize(
    "kwargs", [dict(particle_type="spin"), dict(particle_type="spinless_fermion")]
)
def test_rejects_other_particles(kwargs):
    qtx.sites.Chain(4, **kwargs)
    with pytest.raises(ValueError, match="spinful"):
        vaq.check_lattice()


def test_rejects_single_occupancy_and_general_sites():
    qtx.sites.Chain(4, particle_type="spinful_fermion", double_occ=False)
    with pytest.raises(ValueError, match="double occupancy"):
        vaq.check_lattice()
    qtx.sites.Sites._SITES = None
    qtx.sites.Sites(4, particle_type="spinful_fermion")
    with pytest.raises(ValueError, match="Lattice"):
        vaq.check_lattice()
