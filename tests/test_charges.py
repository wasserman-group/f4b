"""Automatic charge ensemble: optimization of the fragment electron numbers (electronegativity equalization, cusps)."""
import numpy as np
import pytest

from f4b import charges as ch
from f4b import fgto, pdft
from f4b.ensemble import _normalize, charge_plan

INF = np.inf


# ------------------------------------------------------------------ slopes and group energies
def test_slopes_fractional_and_integer():
    Eg = {0: 0.0, 1: -0.5, 2: -0.4, 3: 0.1}
    assert ch.slopes(0.3, Eg) == (-0.5, -0.5)                         # E'(1) - E'(0) on both sides
    assert ch.slopes(1.7, Eg) == pytest.approx((0.1, 0.1))
    assert ch.slopes(1.0, Eg) == pytest.approx((-0.5, 0.1))            # cusp: left E'(1)-E'(0), right E'(2)-E'(1)
    assert ch.slopes(0.0, Eg) == (-INF, -0.5)                          # no electrons can be removed
    assert ch.slopes(3.0, Eg) == (0.5, INF)                            # no member with 4 electrons (more than the molecule)


def test_group_energies_average_configuration_states_by_omega():
    class M:
        def __init__(self, n, omega=None, group=None):
            self.nelec, self.omega, self.group = n, omega, group
    members = [M(8, 0.25, "g"), M(8, 0.75, "g"), M(9)]
    items = [{"Ep": -1.0}, {"Ep": -2.0}, {"Ep": -5.0}]
    Eg = ch.group_energies(members, items)
    assert Eg[8] == pytest.approx(0.25 * -1.0 + 0.75 * -2.0) and Eg[9] == -5.0


# ------------------------------------------------------------------ KKT step
def test_two_fractional_fragments_move_towards_the_more_electronegative():
    # chi = -g: fragment 1 has the larger chi (smaller slope) and must gain electrons
    d, lam, err, stuck = ch.kkt_step({0: 0.4, 1: 0.6}, {0: -0.2, 1: -0.5}, {0: -0.2, 1: -0.5})
    assert sum(d.values()) == pytest.approx(0.0) and d[1] > 0 > d[0] and stuck == set()
    assert lam == pytest.approx(-0.35) and err == pytest.approx(0.15)


def test_equal_electronegativities_do_not_move():
    d, lam, err, stuck = ch.kkt_step({0: 0.4, 1: 0.6, 2: 1.0}, {0: -0.3, 1: -0.3, 2: -0.3 + 1e-3}, {0: -0.3, 1: -0.3, 2: -0.3 + 1e-3})
    assert err < 1e-3 and all(abs(v) < 1e-3 for v in d.values())


def test_integer_cusp_is_kept_when_the_level_lies_between_the_slopes():
    # fragment 0 at an integer with slopes [-0.1, 0.7] (chi in [-0.7, 0.1]); fragment 1 fractional with slope 0.2
    d, lam, err, stuck = ch.kkt_step({0: 3.0, 1: 0.4}, {0: -0.1, 1: 0.2}, {0: 0.7, 1: 0.2})
    assert stuck == {0} and d[0] == 0.0 and abs(d[1]) < 1e-12 and err < 1e-12


def test_integer_fragment_leaves_the_cusp_when_the_level_is_outside_the_slopes():
    # fragment 1 (slope 0.9) is above the right slope of fragment 0 (0.7): moving an electron from 1 to 0 lowers the energy
    d, lam, err, stuck = ch.kkt_step({0: 3.0, 1: 0.4}, {0: -0.1, 1: 0.9}, {0: 0.7, 1: 0.9})
    assert stuck == set() and d[0] > 0 > d[1] and sum(d.values()) == pytest.approx(0.0)
    # fragment 1 (slope -0.6) is below the left slope of fragment 0 (-0.1): the electron goes from 0 to 1
    d, lam, err, stuck = ch.kkt_step({0: 3.0, 1: 0.4}, {0: -0.1, 1: -0.6}, {0: 0.7, 1: -0.6})
    assert d[0] < 0 < d[1] and stuck == set()


def test_all_pinned_feasible_and_infeasible():
    d, lam, err, stuck = ch.kkt_step({0: 3.0, 1: 1.0}, {0: -0.2, 1: -0.1}, {0: 0.5, 1: 0.6})
    assert stuck == {0, 1} and err == 0.0 and lam == pytest.approx(-0.1)              # intervals overlap: LiH-like integer optimum
    d, lam, err, stuck = ch.kkt_step({0: 2.0, 1: 1.0}, {0: 0.7, 1: -0.1}, {0: 1.2, 1: 0.5})
    assert d[1] > 0 > d[0] and stuck == set()                                       # disjoint intervals: electrons flow


def test_zero_electrons_are_held_while_adding_an_electron_would_raise_the_energy():
    # fragment 0 has no electrons (right slope +0.5: adding one costs energy), fragment 1 is fractional with slope 0.2: nothing moves
    d, lam, err, stuck = ch.kkt_step({0: 0.0, 1: 0.6}, {0: -INF, 1: 0.2}, {0: 0.5, 1: 0.2})
    assert stuck == {0} and d[0] == 0.0 and abs(d[1]) < 1e-12
    # right slope -0.3: adding an electron lowers the energy, it comes from fragment 1
    d, lam, err, stuck = ch.kkt_step({0: 0.0, 1: 0.6}, {0: -INF, 1: 0.2}, {0: -0.3, 1: 0.2})
    assert d[0] > 0 > d[1] and stuck == set()


def test_kkt_sum_rule_for_many_fragments():
    rng = np.random.RandomState(0)
    N = {k: float(v) for k, v in enumerate(rng.uniform(0.1, 0.9, 5))}
    g = {k: float(v) for k, v in enumerate(rng.normal(size=5))}
    d, lam, err, stuck = ch.kkt_step(N, g, dict(g))
    assert sum(d.values()) == pytest.approx(0.0, abs=1e-12) and err == pytest.approx(max(abs(v - lam) for v in g.values()))


# ------------------------------------------------------------------ step limiting
def test_limit_step_stops_at_integers_bounds_and_maxstep():
    assert ch.limit_step({0: 2.9, 1: 1.1}, {0: 0.3, 1: -0.3}, 4.0, 1.0) == {0: 3.0, 1: 1.0}       # both stop where the first reaches an integer
    new = ch.limit_step({0: 0.2, 1: 3.8}, {0: -0.5, 1: 0.5}, 4.0, 1.0)
    assert new == {0: 0.0, 1: 4.0}                                                                # no negative numbers, none above the total
    new = ch.limit_step({0: 1.2, 1: 0.8}, {0: 0.6, 1: -0.6}, 2.0, 0.1)
    assert new[0] == pytest.approx(1.3) and new[1] == pytest.approx(0.7)                          # maxstep
    new = ch.limit_step({0: 3.0, 1: 1.0}, {0: 0.2, 1: -0.2}, 4.0, 1.0)                           # leaving an integer
    assert new == {0: pytest.approx(3.2), 1: pytest.approx(0.8)}
    assert ch.limit_step({0: 1.5}, {0: 0.0}, 3.0, 1.0) == {0: 1.5}


def test_step_size_shrinks_on_oscillation():
    opt = ch.ChargeOptimizer(2.0, gamma=0.4)
    opt.update({0: 0.5, 1: 1.5}, {0: -0.2, 1: -0.6}, {0: -0.2, 1: -0.6})
    g1 = opt.gamma
    opt.update({0: 0.6, 1: 1.4}, {0: -0.6, 1: -0.2}, {0: -0.6, 1: -0.2})                         # direction reversed
    assert opt.gamma < g1


# ------------------------------------------------------------------ input forms
@pytest.mark.parametrize("spec,expect", [("auto", {"all": ("auto", None)}), (True, {"all": ("auto", None)}), ("all", {"all": ("auto", None)}),
                                         ([0, 1], {0: ("auto", None), 1: ("auto", None)}),
                                         ({0: "auto", 1: ("auto", 0.4)}, {0: ("auto", None), 1: ("auto", 0.4)}),
                                         ({0: "auto", 1: 1.0}, {0: ("auto", None), 1: 1.0})])
def test_automatic_charge_forms(spec, expect):
    assert _normalize({"charge": spec})[0] == expect


def test_charge_plan_fixed_and_free_fragments():
    mol = fgto.M(atom="H 0 0 0; H 0 0 0.74; H 0 0 1.5", basis="sto-3g", charge=1, fragments={0: [0], 1: [1], 2: [2]},
                 ensembles={"charge": {0: "auto", 1: "auto", 2: 1.0}})
    assert mol.auto_charge == [0, 1] and sum(mol.numbers.values()) == pytest.approx(1.0) and all(v >= 0 for v in mol.numbers.values())
    assert mol.frags[2].nelec_avg == pytest.approx(1.0)
    free, fixed, start = charge_plan(mol.frags, {"charge": {0: ("auto", 0.3), 1: "auto", 2: 1.0}})
    assert free == [0, 1] and fixed == pytest.approx(1.0) and start == {0: 0.3}


# ------------------------------------------------------------------ members for automatic numbers
def lih(**kw):
    return fgto.M(atom="Li 0 0 0; H 0 0 3.014", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                  ensembles={"charge": "auto", "spin": [0, 1]}, **kw)


def test_mulliken_start_and_total_electrons():
    mol = lih()
    assert sum(mol.numbers.values()) == pytest.approx(4.0)
    assert 2.5 < mol.numbers[0] < 3.5 and sum(f.nelec_avg for f in mol.frags) == pytest.approx(4.0)
    mol = fgto.M(atom="Li 0 0 0; H 0 0 3.014", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: ("auto", 3.4), 1: ("auto", 0.6)}})
    assert mol.numbers == pytest.approx({0: 3.4, 1: 0.6})                              # given starting numbers are used as they are


def test_members_at_integers_include_the_neighbours_with_zero_weight():
    mol = lih()
    mol.set_charges({0: 3.0, 1: 1.0})
    assert [(m.nelec, round(m.total_weight, 12)) for m in mol.frags[0].members] == [(2, 0.0), (3, 1.0), (4, 0.0)]
    assert [(m.nelec, round(m.total_weight, 12)) for m in mol.frags[1].members] == [(0, 0.0), (1, 1.0), (2, 0.0)]
    mol.set_charges({0: 3.25, 1: 0.75})
    assert [(m.nelec, round(m.total_weight, 12)) for m in mol.frags[0].members] == [(3, 0.75), (4, 0.25)]
    assert sum(f.nelec_avg for f in mol.frags) == pytest.approx(4.0)


def test_no_member_has_more_electrons_than_the_molecule():
    mol = fgto.M(atom=[["H", (-1, 0, 0)], ["H", (1, 0, 0)]], unit="bohr", basis="sto-3g", charge=1, spin=1, fragments={0: [0], 1: [1]},
                 ensembles={"charge": "auto"})
    mol.set_charges({0: 1.0, 1: 0.0})
    assert [m.nelec for m in mol.frags[0].members] == [0, 1] and [m.nelec for m in mol.frags[1].members] == [0, 1]


def test_configuration_weights_survive_a_rebuild():
    mol = fgto.M(atom="F 0 0 0; H 0 0 1.733", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                 ensembles={"charge": "auto", "config": [0]})
    for m in mol.frags[0].members:
        if m.group is not None and m.nelec == 9:
            m.omega = {"0:0:0": 0.7, "0:0:1": 0.2, "0:0:2": 0.1}[m.config.name]
            m.refresh()
    mol.set_charges({0: 9.1, 1: 0.9})
    om = {m.config.name: m.omega for m in mol.frags[0].members if m.group is not None and m.nelec == 9}
    assert om == pytest.approx({"0:0:0": 0.7, "0:0:1": 0.2, "0:0:2": 0.1})
    mol.set_charges({0: 9.0, 1: 1.0})
    names = [(m.nelec, m.config.name if m.config else None, round(m.total_weight, 6)) for m in mol.frags[0].members]
    assert [n for n in names if n[0] == 8] and all(w == 0 for n, c, w in names if n != 9)            # F+ group probed with zero weight


# ------------------------------------------------------------------ P-DFT runs
def run(mol, method="reference", **kw):
    from pyscf import dft
    ks = dft.RKS(mol.mol) if mol.mol.spin == 0 else dft.UKS(mol.mol)
    ks.xc, ks.verbose = "PBE", 0
    ks.grids.level = 3
    ks.kernel()
    opts = dict(method=method, grid_level=3, verbose=0, **kw)
    if method == "reference":
        opts["ref_dm"] = ks.make_rdm1()
    mf = pdft.RKS(mol, **opts)
    mf.kernel()
    return mf


def test_lih_goes_to_the_neutral_atoms_and_reports_the_cusp(capsys):
    mol = lih()
    mf = run(mol, maxiter=40)
    assert mf.charges == pytest.approx({0: 3.0, 1: 1.0})
    ch_ = mf.components["charges"]
    assert ch_[0]["status"] == "cusp (integer)" and ch_[1]["status"] == "cusp (integer)"
    assert ch_[0]["chi_left"] >= ch_[0]["chi_right"] and ch_[1]["chi_left"] >= ch_[1]["chi_right"]
    lo, hi = max(ch_[k]["chi_right"] for k in ch_), min(ch_[k]["chi_left"] for k in ch_)
    assert lo <= hi                                                                    # the chi intervals of the two fragments overlap
    rec = mf.history[-1]
    assert rec["charge_stuck"] == [0, 1] and rec["charge_err"] == 0.0 and "N" in rec
    text = mf.analyze(timer=False)
    assert "optimized by equalizing" in text and "cusp (integer)" in text and "N = 3.000000" in text
    assert sum(m.total_weight for m in mf.fmol.frags[0].members) == pytest.approx(1.0)           # members are those of the best iterate


def test_result_is_consistent_with_the_best_iterate():
    mol = lih()
    mf = run(mol, maxiter=15)
    nel = sum(np.einsum("ij,ij", mf.Da + mf.Db, mf.S) for _ in [0])
    assert nel == pytest.approx(4.0, abs=1e-6)
    assert sum(f.nelec_avg for f in mf.fmol.frags) == pytest.approx(4.0)
    assert mf.charges == pytest.approx(mf.fmol.numbers)
    assert mf.components["residual"] == pytest.approx(0.0, abs=1e-8)                              # the analysis sum rules hold


def test_numbers_can_be_frozen_and_single_free_fragment_is_not_optimized():
    mol = lih()
    start = dict(mol.numbers)
    mf = run(mol, maxiter=6, optimize_charges=False)
    assert mf.charges == pytest.approx(start)
    assert "not optimized" in mf.analyze(timer=False)
    mol = fgto.M(atom="Li 0 0 0; H 0 0 3.014", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: "auto", 1: 1.0}, "spin": [0, 1]})
    mf = run(mol, maxiter=4)
    assert mf.charges == pytest.approx({0: 3.0})                                                  # the remaining electrons: nothing to optimize


def test_equivalent_fragments_keep_equal_numbers():
    mol = fgto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", fragments={0: [0], 1: [1]}, ensembles={"charge": "auto", "spin": [0, 1]})
    mf = run(mol, method="functional-T", maxiter=8, frag_symm="auto")
    assert mf.charges[0] == pytest.approx(mf.charges[1]) and mf.charges[0] == pytest.approx(1.0)


def test_restart_restores_the_electron_numbers(tmp_path):
    mol = lih()
    mf = run(mol, maxiter=30)
    path = mf.save(tmp_path / "state")
    mol2 = lih()
    mol2.set_charges({0: 2.7, 1: 1.3})
    mf2 = run(mol2, maxiter=2, restart=path)
    assert mf2.history[0]["N"] == pytest.approx(mf.charges)


def test_one_electron_mode_electron_numbers():
    mol = fgto.M(atom=[["H", (-1, 0, 0)], ["H", (1, 0, 0)]], unit="bohr", basis="cc-pvqz", charge=1, spin=1, fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: ("auto", 0.7), 1: ("auto", 0.3)}})
    mf = pdft.RKS(mol, method="functional-T", accel="diis", maxiter=14, grid_level=3, verbose=0)
    mf.kernel()
    assert sum(mf.charges.values()) == pytest.approx(1.0) and all(0.0 <= v <= 1.0 for v in mf.charges.values())
    assert max(h["N"][0] for h in mf.history) <= 0.7 + 1e-9                                       # moves toward the symmetric 0.5
