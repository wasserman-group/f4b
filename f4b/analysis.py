"""Energy analysis of a finished P-DFT run: non-additive components of the partition energy, fragment SCF energies Ef_scf and
inversion status.

Definitions (see the design notes): for a functional ``F`` the non-additive part is ``F^nad = F[n_f] - sum_alpha F_alpha[n_alpha]``
and, for ensembles, the fragment functionals are the weighted averages over the members ``i`` of each fragment,
``sum_{i,alpha} f_i,alpha F_alpha[n_i,alpha]``.  With ``F`` = Ts, Eext, EH, Exc and Enn,

    E_p = E[n_f] - E_f = Ts^nad + Eext^nad + EH^nad + Exc^nad + Enn^nad .

``E[n_f]`` comes from the final Kohn-Sham inversion of ``n_f``; every fragment term is evaluated from the fragment
density matrices that are already available (traces with AO matrices and one xc/Hartree evaluation per member).
"""
import numpy as np

COMPONENTS = ("Ts", "Eext", "EH", "Exc", "Enn")


def _frag_nuclear(mol, atoms):
    """External potential matrix of the nuclei of one fragment and their mutual repulsion."""
    nao = mol.nao
    V = np.zeros((nao, nao))
    Z = mol.atom_charges()
    X = mol.atom_coords()
    for a in atoms:
        with mol.with_rinv_at_nucleus(a):
            V -= Z[a] * mol.intor("int1e_rinv")
    Enn = 0.0
    for i, a in enumerate(atoms):
        for b in atoms[i + 1:]:
            Enn += Z[a] * Z[b] / np.linalg.norm(X[a] - X[b])
    return V, Enn


def _member_components(mf, T, V, Enn, item):
    m = item["m"]
    if m.nelec == 0:
        return dict(Ts=0.0, Eext=0.0, EH=0.0, Exc=0.0, Enn=Enn)
    Da, Db = item["Da"], item["Db"]
    D = Da + Db
    comp = dict(Ts=float(np.einsum("ij,ij", T, D)), Eext=float(np.einsum("ij,ij", V, D)), Enn=Enn)
    if mf._1e:                               # one electron: Hartree and exchange cancel exactly
        comp["EH"] = comp["Exc"] = 0.0
    else:
        comp["EH"] = float(mf.coulomb.EH(D))
        comp["Exc"] = float(mf.grid.xc(mf.fxcf, Da, Db)[0])
    return comp


def fragment_components(mf):
    """Components of the fragment energies, ``[dict per fragment]`` (ensemble averages over the members, current weights).

    ``sum`` of the components of a fragment equals its energy ``E_alpha`` (without the partition potential)."""
    fr = mf.frag_result
    fmol = mf.fmol
    T = mf.mol.intor("int1e_kin")
    sym = getattr(mf.frags, "sym", None)
    out = [None] * fmol.nfrag
    for k, frag in enumerate(fmol.frags):
        if sym is not None and sym.orbits[k][0] != k:
            continue
        V, Enn = _frag_nuclear(mf.mol, list(frag.atoms))
        tot = dict.fromkeys(COMPONENTS, 0.0)
        for item in fr.raw[k]:
            comp = _member_components(mf, T, V, Enn, item)
            for key in COMPONENTS:
                tot[key] += item["m"].total_weight * comp[key]
        tot["E"] = sum(tot[key] for key in COMPONENTS)
        out[k] = tot
    for k in range(fmol.nfrag):                           # symmetry-related fragments: same components as their representative
        if out[k] is None:
            out[k] = dict(out[sym.orbits[k][0]])
    return out


def _member_label(m):
    s = f"({m.na},{m.nb})"
    if m.config is not None:
        s += " " + (m.config.desc or m.config.name)
    return s


def ensemble_members(mf):
    """SCF energies of the members (ensemble components) of every fragment, ``[list of dicts per fragment]``.

    Each dict: ``label``, ``na``, ``nb``, ``charge`` (relative to the neutral fragment), ``weight`` (total weight in the
    fragment ensemble, spin-flip partner included), ``omega`` (weight inside a configuration group or None), ``E_scf`` (energy of
    the member SCF with the partition potential included, ``E'_i``) and ``E`` (without ``Vp``: ``E'_i - Tr[D_i Vp]``).  They are
    the energies of the SCF calculations that were done, so nothing is recomputed:  ``E_alpha' = sum_i w_i E'_i`` and
    ``Ef_scf = sum_alpha E_alpha' = E_f + int n_f v_p``."""
    fr = mf.frag_result
    sym = getattr(mf.frags, "sym", None)
    out = []
    for k, frag in enumerate(mf.fmol.frags):
        rep = k if sym is None else sym.orbits[k][0]
        items = fr.raw[rep]
        out.append([dict(label=_member_label(m), na=m.na, nb=m.nb, charge=m.charge, weight=float(m.total_weight),
                         omega=float(m.omega) if m.group is not None else None, E_scf=float(it["Ep"]), E=float(it["E"]))
                    for m, it in zip(frag.members, items)])
    return out


def electron_numbers(mf):
    """Electron numbers of the fragments with an automatic charge ensemble and their electronegativities, ``None`` if there is none.

    ``{fragment: dict(N, chi_left, chi_right, status)}`` with ``chi = -(E'(n+1) - E'(n))`` from the member SCF energies of the final
    iteration (``chi_left = chi_right`` for a fractional ``N``; at an integer the two sides of the cusp: ``status`` is ``'cusp'`` when the
    minimum is at that integer, i.e. ``chi_right <= chi <= chi_left`` for a common ``chi``)."""
    if not mf.fmol.auto_charge:
        return None
    best = getattr(mf, "_best_rec", None) or {}
    gl, gr = best.get("charge_gl"), best.get("charge_gr")
    out = {}
    for k in mf.fmol.auto_charge:
        entry = dict(N=float(mf.charges[k]), chi_left=None, chi_right=None, status="")
        if gl is not None:
            entry["chi_left"], entry["chi_right"] = -gl[k], -gr[k]
            integer = abs(entry["N"] - round(entry["N"])) < 1e-9
            entry["status"] = ("cusp (integer)" if k in best.get("charge_stuck", []) else "integer, not at the cusp") if integer else "fractional"
        out[k] = entry
    return out


def density_l1(mf, D1, D2):
    """Integral of |n_1 - n_2| for two (spin-summed) AO density matrices."""
    from .functionals import rho_grad
    err = 0.0
    for _, w, ao in mf.grid.blocks():
        err += np.dot(w, np.abs(rho_grad(ao, D1)[0] - rho_grad(ao, D2)[0]))
    return float(err)


def analyze_energies(mf):
    """Fill ``mf.components`` and the extra keys of ``mf.scf_summary`` (non-additive terms, Ef_scf, ensemble energies, inversion status)."""
    s = mf.scf_summary
    frags = fragment_components(mf)
    whole = dict(Ts=s["Ts"], Eext=s["E_ext"], EH=s.get("E_H", 0.0), Exc=s.get("E_xc", 0.0), Enn=s["E_nn"])
    whole["E"] = sum(whole.values())
    fsum = {key: sum(f[key] for f in frags) for key in COMPONENTS}
    fsum["E"] = sum(fsum.values())
    nad = {key: whole[key] - fsum[key] for key in COMPONENTS}
    nad["E"] = sum(nad[key] for key in COMPONENTS)

    Vp = mf.Vp
    Da, Db = mf.Da, mf.Db
    int_vp = float(np.einsum("ij,ij", Vp, Da + Db)) if Vp.ndim == 2 else float(np.einsum("ij,ij", Vp[0], Da)
                                                                               + np.einsum("ij,ij", Vp[1], Db))
    inv = None
    if not mf._1e:
        res = mf.inv_result
        inv = dict(converged=bool(res.success), grad_norm=float(res.grad_norm), reg=res.reg, nit=res.nit, dD=float(res.dD),
                   dn_L1=density_l1(mf, res.D[0] + res.D[1], Da + Db))
    ens = ensemble_members(mf)
    ef_scf = mf.e_f + int_vp
    mf.components = dict(whole=whole, fragments=fsum, per_fragment=frags, nad=nad, int_n_vp=int_vp, E_f=mf.e_f, Ef_scf=ef_scf,
                         ensemble=ens, residual=fsum["E"] - mf.e_f, inversion=inv, charges=electron_numbers(mf))
    s.update({f"{k}_nad": nad[k] for k in COMPONENTS})
    s.update(Ef_scf=ef_scf, int_n_vp=int_vp, ensemble_energies={k: np.array([m["E_scf"] for m in ms]) for k, ms in enumerate(ens)})
    if inv is not None:
        s.update(inv_converged=inv["converged"], inv_grad_norm=inv["grad_norm"], inv_reg=inv["reg"], inv_dn_L1=inv["dn_L1"])
    return mf.components


def report(mf, fragments=False, timer=True):
    """Text of the analysis report."""
    c = mf.components
    s = mf.scf_summary
    names = dict(Ts="Ts", Eext="E_ext", EH="E_H", Exc="E_xc", Enn="E_nn")
    lines = [f"---- P-DFT analysis: method {mf.method}, xc {mf.xc} (fragments: {mf.fxc_name}), "
             f"{'converged' if mf.converged else 'NOT converged'} after {mf.niter} iterations ----",
             "Energy components (Eh)         whole system   sum of fragments    non-additive"]
    for key in COMPONENTS:
        lines.append(f"  {names[key]:6s}               {c['whole'][key]:16.8f}  {c['fragments'][key]:16.8f}  {c['nad'][key]:14.8f}")
    lines.append(f"  total  (E | E_f | E_p)  {c['whole']['E']:16.8f}  {c['fragments']['E']:16.8f}  {c['nad']['E']:14.8f}")
    lines.append(f"  check: sum of fragment components - E_f = {c['residual']:.1e}; "
                 f"E_p = E - E_f = {s['Ep']:.8f}; sum of non-additive terms - E_p = {c['nad']['E'] - s['Ep']:.1e}")
    lines.append(f"  int n_f v_p dr = {c['int_n_vp']:.8f};  Ef_scf = E_f + int n_f v_p = {c['Ef_scf']:.8f}  "
                 "(= sum of the fragment SCF energies, v_p included)")
    lines.append("  (int n_f v_p, hence Ef_scf and the SCF energies below, depend on the arbitrary additive constant of v_p; E_f and E_p do not)")
    lines.append("Fragment SCF energies E'_i = E_i + Tr[D_i v_p] of the ensemble members (v_p included; E_alpha' = sum_i w_i E'_i):")
    for k, ms in enumerate(c["ensemble"]):
        lines.append(f"  f{k}_ensemble_energies: [" + ", ".join(f"{m['E_scf']:.8f}" for m in ms) + "]")
    for k, ms in enumerate(c["ensemble"]):
        ea = sum(m["weight"] * m["E_scf"] for m in ms)
        lines.append(f"  fragment {k}: E_f{k}' = {ea:.8f}")
        for i, m in enumerate(ms):
            om = "" if m["omega"] is None else f"  omega={m['omega']:.4f}"
            lines.append(f"    [{i}] {m['label']:24s} charge {m['charge']:+d}  weight {m['weight']:.6f}{om}   E' = {m['E_scf']:.8f}")
    if c.get("charges"):
        opt = getattr(mf, "_charges_optimized", True)
        lines.append("Fragment electron numbers " + ("(optimized by equalizing the fragment electronegativities chi = -dE'/dN, E' with v_p):" if opt else
                                                       "(Mulliken start, not optimized):"))
        for k, e in c["charges"].items():
            if e["chi_left"] is None:
                lines.append(f"  fragment {k}: N = {e['N']:.6f}")
                continue
            chi = (f"chi = {e['chi_left']:+.5f}" if abs(e["chi_left"] - e["chi_right"]) < 1e-12 else
                   f"chi in [{min(e['chi_left'], e['chi_right']):+.5f}, {max(e['chi_left'], e['chi_right']):+.5f}] (left/right of the integer)")
            lines.append(f"  fragment {k}: N = {e['N']:.6f}   {e['status']:24s} {chi}")
        hist = [h for h in mf.history if h.get("charge_err") is not None]
        if hist:
            lines.append(f"  largest difference of electronegativities between fragments in the last iteration: {hist[-1]['charge_err']:.2e} Eh "
                         "(zero at a cusp: the integer is the minimum of E_f); reliable only if v_p is converged (see the residual above)")
    inv = c["inversion"]
    if inv is None:
        lines.append("Kohn-Sham inversion: not used (exact one-electron mode: Ts is von Weizsaecker, E_H = E_xc = 0)")
    else:
        reg = "none" if inv["reg"] is None else f"{inv['reg']:g}"
        nit = "" if inv["nit"] is None else f", {inv['nit']} optimizer iterations"
        lines.append(f"Kohn-Sham inversion of n_f (gives Ts, hence E and E_p): {'converged' if inv['converged'] else 'NOT CONVERGED'}"
                     f" (|grad| = {inv['grad_norm']:.1e}, regularization {reg}{nit}; "
                     f"density error int|n_inv - n_f| = {inv['dn_L1']:.2e})")
        if inv["reg"] is not None or inv["dn_L1"] > 1e-3:
            lines.append("  note: the components of the whole system are evaluated on the inverted density; with a regularized or inexact inversion "
                         "they shift with the regularization much more than their sum E does (H2 test: Ts by 5e-2 Eh, E by 1e-4 Eh)")
        if not inv["converged"]:
            lines.append("  warning: the final inversion did not converge; Ts, E, E_p and the non-additive terms are less reliable")
    if "L1" in s:
        lines.append(f"L1 density error vs reference: {s['L1']:.6f}")
    if fragments:
        lines.append("Fragments (ensemble averages)        Ts          E_ext           E_H           E_xc           E_nn          E_alpha")
        for k, f in enumerate(c["per_fragment"]):
            lines.append(f"  fragment {k:<3d}  " + "  ".join(f"{f[key]:13.6f}" for key in COMPONENTS) + f"  {f['E']:13.6f}")
    if timer:
        lines.append(str(mf.timer))
    return "\n".join(lines)
