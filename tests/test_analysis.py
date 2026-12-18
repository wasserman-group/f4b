"""Energy analysis report: non-additive components, E' and inversion status; inversion status in the iteration log."""
import numpy as np
import pytest

from f4b import analysis, fgto, pdft

COMP = ("Ts", "Eext", "EH", "Exc", "Enn")


def run(mol, method="functional-T", **kw):
    mf = pdft.RKS(mol, method=method, verbose=kw.pop("verbose", 0), **{"maxiter": 3, "grid_level": 3, **kw})
    mf.kernel()
    return mf


def check_sum_rules(mf):
    c = mf.components
    assert c["residual"] == pytest.approx(0.0, abs=1e-9)                                  # fragment components add up to E_f
    assert c["nad"]["E"] == pytest.approx(mf.Ep, abs=1e-9)                               # non-additive terms add up to E_p
    for key in COMP:
        assert c["nad"][key] == pytest.approx(c["whole"][key] - c["fragments"][key])
        assert mf.scf_summary[key + "_nad"] == pytest.approx(c["nad"][key])
    assert c["Ef_scf"] == pytest.approx(mf.e_f + c["int_n_vp"])                          # Ef_scf = E_f + int n_f v_p
    assert c["Ef_scf"] == pytest.approx(mf.frag_result.Eprime.sum(), abs=1e-9)           # = sum of the fragment SCF energies
    assert "E_prime" not in c and "E_prime" not in mf.scf_summary
    ens = c["ensemble"]
    assert len(ens) == mf.fmol.nfrag
    for k, frag in enumerate(mf.fmol.frags):
        assert len(ens[k]) == len(frag.members) and mf.scf_summary["ensemble_energies"][k] == pytest.approx([m["E_scf"] for m in ens[k]])
        assert sum(m["weight"] * m["E_scf"] for m in ens[k]) == pytest.approx(mf.frag_result.Eprime[k], abs=1e-9)   # E_alpha' = sum w_i E'_i
        assert sum(m["weight"] * m["E"] for m in ens[k]) == pytest.approx(mf.frag_result.E[k], abs=1e-9)             # without v_p
        assert sum(m["weight"] for m in ens[k]) == pytest.approx(1.0)
    assert sum(f["E"] for f in c["per_fragment"]) == pytest.approx(mf.e_f, abs=1e-9)


def test_h2_inversion_components(h2):
    mf = run(h2, "inversion")
    check_sum_rules(mf)
    c = mf.components
    assert c["nad"]["Enn"] == pytest.approx(mf.mol.energy_nuc())                         # single-atom fragments: Enn only in nad
    assert c["fragments"]["Enn"] == 0.0
    assert c["nad"]["EH"] > 0 and c["nad"]["Eext"] < 0 and c["nad"]["Ts"] < 0           # signs for a bond
    inv = c["inversion"]
    assert set(inv) == {"converged", "grad_norm", "reg", "nit", "dD", "dn_L1"} and inv["dn_L1"] >= 0
    assert mf.scf_summary["inv_converged"] == inv["converged"]


def test_fragment_nuclear_potentials_add_up(h2):
    mf = run(h2, maxiter=1)
    V = sum(analysis._frag_nuclear(mf.mol, list(f.atoms))[0] for f in mf.fmol.frags)
    assert np.abs(V - mf.Vext).max() < 1e-10


def test_charge_and_config_ensembles_and_multiatom_fragments():
    lih = fgto.M(atom="Li 0 0 0; H 0 0 3.014", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: 3.43174, 1: 0.56826}, "spin": [0, 1]})
    check_sum_rules(run(lih))
    hf = fgto.M(atom="F 0 0 0; H 0 0 1.733", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                ensembles={"charge": {0: 8.8, 1: 1.2}, "config": [0], "spin": [0, 1]})
    check_sum_rules(run(hf))
    co2 = fgto.M(atom="O 0 0 -2.2; C 0 0 0; O 0 0 2.2", unit="bohr", basis="sto-3g", fragments={0: [1, 2], 1: [0]},
                 ensembles={"charge": {0: 13.75, 1: 8.25}, "config": [1], "spin": [0, 1]})
    mf = run(co2, maxiter=2)
    check_sum_rules(mf)
    assert mf.components["fragments"]["Enn"] == pytest.approx(6.0 * 8.0 / 2.2)           # the C-O nuclear repulsion of fragment CO


def test_frag_symm_copies_the_components(h2):
    mf = run(h2, frag_symm="auto")
    check_sum_rules(mf)
    f0, f1 = mf.components["per_fragment"]
    assert f0 == f1


def test_one_electron_mode_report():
    mol = fgto.M(atom=[["H", (-1, 0, 0)], ["H", (1, 0, 0)]], unit="bohr", basis="cc-pvdz", charge=1, spin=1, fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: 0.5, 1: 0.5}})
    mf = run(mol, maxiter=2)
    check_sum_rules(mf)
    assert mf.components["inversion"] is None
    assert mf.components["whole"]["EH"] == 0.0 and mf.components["nad"]["Exc"] == 0.0
    text = mf.analyze(timer=False)                       # used to raise KeyError in the one-electron mode
    assert "one-electron mode" in text


def test_report_text_and_return(h2, capsys):
    mf = run(h2, "inversion", maxiter=2)
    text = mf.analyze(timer=False)
    out = capsys.readouterr().out
    assert text in out
    for word in ("non-additive", "E_ext", "E_H", "E_xc", "E_nn", "Ef_scf = E_f + int n_f v_p", "f0_ensemble_energies: [", "Kohn-Sham inversion of n_f", "converged"):
        assert word in text
    assert "Fragments (ensemble averages)" in mf.analyze(fragments=True, timer=False)


def test_verbose_run_prints_the_report_and_inversion_status_each_iteration(h2, capsys):
    pdft.RKS(h2, method="inversion", maxiter=2, grid_level=3, verbose=1).kernel()
    out = capsys.readouterr().out
    its = [l for l in out.splitlines() if l.startswith("  it ")]
    assert len(its) == 2 and all(" inv: " in l and "|g|=" in l and "reg=" in l and "dn=" in l for l in its)
    assert all("inv: conv" in l or "inv: NOT CONV" in l for l in its)
    assert "P-DFT analysis" in out and out.count("P-DFT analysis") == 1


def test_functional_method_log_has_no_inversion_status(h2, capsys):
    pdft.RKS(h2, method="functional-T", maxiter=2, grid_level=3, verbose=1).kernel()
    its = [l for l in capsys.readouterr().out.splitlines() if l.startswith("  it ")]
    assert its and not any("inv:" in l for l in its)


def test_history_stores_the_inversion_status(h2):
    mf = run(h2, "inversion", maxiter=2)
    for rec in mf.history:
        assert {"inv_ok", "inv_g", "inv_reg", "inv_nit", "inv_dn", "inv_dD"} <= set(rec)
        assert isinstance(rec["inv_ok"], bool) and rec["inv_g"] >= 0


def test_failed_inversion_is_flagged_in_the_report(h2):
    mf = run(h2, "functional-T", maxiter=1)
    mf.components["inversion"]["converged"] = False
    assert "NOT CONVERGED" in analysis.report(mf, timer=False) and "less reliable" in analysis.report(mf, timer=False)


def test_ensemble_energies_list_every_member_scf_energy():
    hf = fgto.M(atom="F 0 0 0; H 0 0 1.733", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                ensembles={"charge": {0: 9.0, 1: 1.0}, "config": [0]})
    mf = run(hf)
    e = mf.scf_summary["ensemble_energies"]
    assert len(e[1]) == 1 and len(e[0]) == 3                                           # H: one component, F: three configurations
    ens = mf.components["ensemble"]
    assert [m["label"] for m in ens[0]] == ["(5,4) b-hole0", "(5,4) b-hole1", "(5,4) b-hole2"]
    text = mf.analyze(timer=False)
    assert "f1_ensemble_energies: [" in text and "f0_ensemble_energies: [" in text and "b-hole2" in text and "omega=" in text


def test_ensemble_energies_with_frag_symm_and_zero_electron_members(h2):
    mf = run(h2, frag_symm="auto")
    e = mf.scf_summary["ensemble_energies"]
    assert e[0] == pytest.approx(e[1])
    lih = fgto.M(atom="Li 0 0 0; H 0 0 3.014", unit="bohr", basis="sto-3g", fragments={0: [0], 1: [1]},
                 ensembles={"charge": {0: 3.43174, 1: 0.56826}})
    mf = run(lih, maxiter=1)
    e = mf.components["ensemble"][1]
    assert [(m["na"], m["nb"]) for m in e] == [(0, 0), (1, 0)] and all(np.isfinite(m["E_scf"]) for m in e)
