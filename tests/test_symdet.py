"""Geometry-first detection of degenerate shells (f4b.symdet), its cross-check of the energy groups and the diagnostics."""
import warnings

import numpy as np
import pytest
from pyscf import gto

from f4b import fgto, symdet
from f4b.shells import NonDegenerate, Reference


def Z_of(atom):
    return int(sum(gto.mole.charge(a.split()[0]) for a in atom.split(";")))


def whole(atom, N, basis="sto-3g", **kw):
    Z = Z_of(atom)
    return fgto.M(atom=atom, unit="bohr", basis=basis, fragments={0: list(range(atom.count(";") + 1))}, charge=Z - N, spin=N % 2,
                  fcharge={0: Z - N}, **kw)


def analyse(atom, N, **kw):
    """(shells object, hund, number of states, warnings) of the whole molecule as one fragment."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mol = whole(atom, N, **kw)
        ref = mol.shells(0, N)
        na, nb = ref.hund()
        n = len(ref.states(na, nb))
    return mol, ref, (na, nb), n, [str(x.message) for x in w]


H2O = "O 0 0 0; H 1.43 1.11 0; H -1.43 1.11 0"
O3 = "O 0 0 0; O 2.3 0 0; O 2.3 1.0 3.5"
ETHYLENE = "C 0 0 1.26; C 0 0 -1.26; H 0 1.75 2.33; H 0 -1.75 2.33; H 0 1.75 -2.33; H 0 -1.75 -2.33"
CH = 1.18 * 1.8897
CH4 = f"C 0 0 0; H {CH} {CH} {CH}; H {CH} {-CH} {-CH}; H {-CH} {CH} {-CH}; H {-CH} {-CH} {CH}"
NH = [(1.9 * np.sin(np.deg2rad(106)) * np.cos(2 * np.pi * k / 3), 1.9 * np.sin(np.deg2rad(106)) * np.sin(2 * np.pi * k / 3),
       -1.9 * np.cos(np.deg2rad(106))) for k in range(3)]
NH3 = "N 0 0 0; " + "; ".join(f"H {x} {y} {z}" for x, y, z in NH)
ALLENE = "C 0 0 0; C 0 0 2.5; C 0 0 -2.5; H 1.75 0 3.5; H -1.75 0 3.5; H 0 1.75 -3.5; H 0 -1.75 -3.5"


def _noisy_benzene_xyz(noise, seed=0):
    rng = np.random.default_rng(seed)
    X, S = [], []
    for k in range(6):
        a = np.pi / 3 * k
        for s, R in (("C", 2.6355), ("H", 4.6355)):
            X.append([R * np.cos(a) + noise * rng.standard_normal(), R * np.sin(a) + noise * rng.standard_normal(), 0.0])
            S.append(s)
    return np.array(X), S


def benzene(decimals=8, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    atoms = []
    for k in range(6):
        a = np.pi / 3 * k
        for s, R in (("C", 2.6355), ("H", 4.6355)):
            atoms.append(f"{s} {R * np.cos(a) + noise * rng.standard_normal():.{decimals}f} "
                         f"{R * np.sin(a) + noise * rng.standard_normal():.{decimals}f} 0")
    return "; ".join(atoms)


# ------------------------------------------------------------------ the geometry decides without calculation
@pytest.mark.parametrize("atom,N", [(H2O, 10), (H2O, 9), (O3, 24), (O3, 23), (ETHYLENE, 16), (ETHYLENE, 15)])
def test_low_symmetry_fragments_need_no_shell_calculation(atom, N):
    mol, ref, hund, n, w = analyse(atom, N)
    assert isinstance(ref, NonDegenerate) and ref.groups == []
    assert hund == ((N + N % 2) // 2, (N - N % 2) // 2) and n == 0 and w == []            # lowest spin, no ensemble
    assert not mol._geoms[0].needs_reference and not mol._geoms[0].nominal.degenerate
    assert "no orbitals are degenerate by symmetry" in repr(ref)


def test_full_calculation_can_be_forced_and_agrees():
    mol = whole(H2O, 10)
    full = mol.shells(0, 10, full=True)
    assert isinstance(full, Reference) and all(len(g) == 1 for g in full.groups) and full.hund() == (5, 5)
    assert full.states(5, 5) == []


@pytest.mark.parametrize("atom,order,degenerate", [(H2O, 4, False), (O3, 2, False), (ETHYLENE, 8, False), (CH4, 24, True), (NH3, 6, True),
                                                    (ALLENE, 8, True), (benzene(), 24, True)])
def test_point_group_orders_and_degenerate_irreps(atom, order, degenerate):
    mol = whole(atom, Z_of(atom))
    cls = mol._geometry(mol.frags[0]).nominal
    assert cls.kind == "molecule" and cls.order == order and cls.degenerate is degenerate


def test_atoms_and_linear_molecules_are_always_degenerate():
    for atom, kind in (("F 0 0 0", "atom"), ("C 0 0 0; O 0 0 2.1", "linear"), ("O 0 0 -2.2; C 0 0 0; O 0 0 2.2", "linear")):
        X = np.array([[float(v) for v in a.split()[1:]] for a in atom.split(";")])
        cls = symdet.classify(X, [a.split()[0] for a in atom.split(";")], 2e-3)
        assert cls.kind == kind and cls.degenerate


# ------------------------------------------------------------------ symmetry-required degeneracy in symmetric molecules
@pytest.mark.parametrize("atom,N,hund,nstates", [
    (CH4, 10, (5, 5), 0), (CH4, 9, (5, 4), 3), (CH4, 8, (5, 3), 3),
    (NH3, 10, (5, 5), 0), (NH3, 7, (4, 3), 2),
    (ALLENE, 22, (11, 11), 0), (ALLENE, 21, (11, 10), 2),
])
def test_symmetric_molecules(atom, N, hund, nstates):
    _, ref, h, n, _ = analyse(atom, N)
    assert isinstance(ref, Reference) and h == hund and n == nstates


# ------------------------------------------------------------------ geometry noise
@pytest.mark.parametrize("kwargs", [dict(decimals=3), dict(noise=1e-3), dict(noise=5e-4, decimals=4)])
def test_rounded_or_noisy_benzene_is_symmetrized(kwargs):
    mol, ref, hund, n, w = analyse(benzene(**kwargs), 41)
    geo = mol._geoms[0]
    assert geo.nominal.order == 24 and geo.X_sym is not None and not geo.exact
    assert hund == (21, 20) and n == 2                                      # e1g pair: cation has two states
    assert any("symmetrized geometry" in m for m in w)


def test_exact_benzene_is_not_modified():
    mol = whole(benzene(8), 41)
    geo = mol._geometry(mol.frags[0])
    assert geo.exact and geo.X_sym is None


def test_noise_beyond_the_tolerance_is_flagged_not_silent():
    mol, ref, hund, n, w = analyse(benzene(noise=5e-3), 41)
    geo = mol._geoms[0]
    assert geo.inconclusive and geo.needs_reference and geo.X_sym is None
    assert any("inconclusive" in m for m in w)                              # tells the user and how to fix it
    assert hund == (21, 20)
    mol2, ref2, hund2, n2, w2 = analyse(benzene(noise=5e-3), 41, sym_tol=1e-2)
    assert mol2._geoms[0].nominal.order == 24 and not mol2._geoms[0].inconclusive and n2 == 2     # a larger tolerance recovers the symmetry


def test_operations_that_are_not_a_group_are_inconclusive():
    geo = symdet.FragmentGeometry(*_noisy_benzene_xyz(5e-3), sym_tol=2e-3)
    assert geo.inconclusive and not geo.exact and geo.X_sym is None
    assert any("inconclusive" in m for m in geo.notes)
    X, S = _noisy_benzene_xyz(5e-3)
    assert symdet.is_group([R for R, _ in symdet.classify(X, S, 1e-2).ops], tol=0.1)      # the larger tolerance gives a real group
    assert not symdet.is_group(np.array([np.eye(3), np.diag([-1.0, 1, 1]), np.diag([1.0, -1, 1]), np.diag([1.0, 1, -1])]))   # products missing


def test_clearly_distorted_geometry_is_nondegenerate():
    mol, ref, hund, n, w = analyse(benzene(noise=1e-1), 41)
    assert isinstance(ref, NonDegenerate) and n == 0 and w == []


def test_slightly_bent_linear_molecule_is_treated_as_linear():
    _, ref, hund, n, w = analyse("O 0 0 -2.2; C 0 0 0; O 0.01 0 2.2", 21)
    assert hund == (11, 10) and n == 2 and any("symmetrized geometry" in m for m in w)
    _, ref2, hund2, n2, w2 = analyse("O 0 0 -2.2; C 0 0 0; O 1.5 0 2.2", 21)      # clearly bent: Cs, 1-dimensional irreps only
    assert isinstance(ref2, NonDegenerate) and n2 == 0


def test_tolerances_are_options():
    mol = whole("O 0 0 -2.2; C 0 0 0; O 0.01 0 2.2", 21, sym_tol=1e-4)
    assert mol.sym_tol == 1e-4 and mol.deg_tol == 5e-5
    assert not mol._geometry(mol.frags[0]).nominal.kind == "linear"
    assert whole("F 0 0 0", 9, deg_tol=1e-6).deg_tol == 1e-6


# ------------------------------------------------------------------ accidental near-degeneracy
@pytest.mark.parametrize("R", [12.0, 14.0, 20.0])
def test_stretched_dimer_is_not_a_degenerate_pair(R):
    """sigma_g and sigma_u are different irreps of D_inf_h: no degeneracy however close in energy (it was a spurious triplet)."""
    _, ref, hund, n, w = analyse(f"H 0 0 0; H 0 0 {R}", 2, basis="cc-pvdz")
    assert hund == (1, 1) and n == 0
    if R >= 14:
        assert any("accidental near-degeneracy" in m for m in w) and ref.split_groups >= 1
    else:
        assert any("almost degenerate" in m for m in w)                       # gap just above deg_tol: the grey zone is reported


def test_heteronuclear_stretched_molecule_splits_equal_irreps_by_energy():
    """Two sigma orbitals of the same irrep become accidentally degenerate: chunked by energy, not kept as one group."""
    _, ref, hund, n, w = analyse("Li 0 0 0; H 0 0 30.0", 4, basis="cc-pvdz")
    assert hund == (2, 2) and n == 0


# ------------------------------------------------------------------ the shells of atoms and linear molecules are unchanged
@pytest.mark.parametrize("atom,N,nstates", [("F 0 0 0", 9, 3), ("O 0 0 0", 8, 3), ("C 0 0 0", 6, 3), ("O 0 0 0", 7, 0),
                                            ("C 0 0 0; O 0 0 2.132", 15, 2), ("O 0 0 0; O 0 0 2.3", 15, 2)])
def test_atoms_and_linear_molecules_without_warnings(atom, N, nstates):
    _, ref, hund, n, w = analyse(atom, N)
    assert n == nstates and w == [] and ref.notes == []


def test_diagnostics_are_available():
    ref = whole("C 0 0 0; O 0 0 2.132", 14).shells(0, 14)
    assert ref.spread < 1e-5 and ref.gap > 1e-2


def test_operations_are_a_group():
    mol = whole(benzene(8), 41)
    Rs, c = mol._geometry(mol.frags[0]).operations()
    assert len(Rs) == 24 and symdet.real_classes(Rs) is not None


def test_ao_representation_of_operations_is_exact_for_benzene():
    mol = whole(benzene(8), 41)
    ref = mol.shells(0, 41)
    Rs, c = mol._geometry(mol.frags[0]).operations()
    Us = symdet.ao_transforms(ref.mol, Rs, c)
    assert Us is not None and len(Us) == 24
    S = ref.S
    for U in Us:
        assert np.abs(U.T @ S @ U - S).max() < 1e-5                      # the AO representation is orthogonal
