"""Molecule with fragments (``fgto`` = fragment GTO).

Example::

    from f4b import fgto
    mol = fgto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz',
                 fragments={0: [0], 1: [1]},                  # fragment index -> atom indices
                 ensembles={'spin': [0, 1]})                  # see f4b.ensemble for 'charge' / 'config'

``fcharge={fragment: charge}`` sets the charge of ion fragments (only needed without a charge ensemble: a charge ensemble
gives the electron numbers directly, e.g. ``{'charge': {0: 1.4, 1: 0.6}}``).  ``fspin={fragment: 2S}`` sets the spin
(2S = N_alpha - N_beta, as ``spin`` in PySCF) of the neutral fragment; the default is the ground-state spin by Hund's rule
(:mod:`f4b.shells`).  The advanced form of the charge ensemble can give the spin of each member (``'spins'``), which overrides
``fspin``.

Atoms and fragments are numbered from 0, atoms in the order written in ``atom`` (rows of a Z-matrix included).
Dummy centres (``X`` in a Z-matrix: no nucleus, no basis) and ghost atoms (``ghost-H``: basis functions, no nucleus)
are not part of any fragment: list only the real atoms in ``fragments``::

    fgto.M(atom='X; X 1 1.0; H 1 1.0 2 90.0; H 1 1.0 2 90.0 3 120.0; H 1 1.0 2 90.0 3 -120.0', unit='bohr',
           charge=1, fragments={0: [2], 1: [3], 2: [4]}, ...)      # rows 0 and 1 are dummies

The supermolecule is a regular
``pyscf.gto.Mole`` (``mol.mol``).  For every fragment calculation the Mole contains *all* atoms of the
supermolecule, those that do not belong to the fragment being ghost atoms, so that every matrix
(density, partition potential) lives in the AO basis of the supermolecule.
"""
import warnings

import numpy as np
from pyscf import gto

from . import symdet
from .ensemble import FragmentSpec, build_members, charge_plan
from .shells import NonDegenerate, Reference


def _symbol(sym):
    return "".join(ch for ch in str(sym).strip() if ch.isalpha() or ch == "-").upper()


def _is_dummy(sym):
    """Z-matrix dummy centre: a bare ``X`` (no nucleus and no basis functions)."""
    return _symbol(sym) == "X"


def _is_ghost(sym):
    """Atom with basis functions but no nucleus (``ghost-H``, ``X-H``)."""
    return _symbol(sym).startswith(("GHOST-", "X-"))


class FragMole:
    def __init__(self, atom=None, basis="cc-pvdz", charge=0, spin=0, unit="angstrom", fragments=None,
                 ensembles=None, fcharge=None, fspin=None, sym_tol=2e-3, deg_tol=5e-5, fbasis="same", verbose=0, **mole_kwargs):
        self.atom, self.basis, self.charge, self.spin, self.unit = atom, basis, charge, spin, unit
        self.fragments, self.ensembles, self.fcharge, self.fbasis = fragments, ensembles, fcharge, fbasis
        self.fspin = fspin
        self.sym_tol, self.deg_tol = sym_tol, deg_tol
        self.verbose = verbose
        self.mole_kwargs = mole_kwargs
        self.mol = None
        self.frags = None

    def build(self):
        if self.fbasis is not None and self.fbasis != "same" and self.fbasis != self.basis:
            raise NotImplementedError("fbasis different from basis is not implemented yet")
        rows = gto.mole.format_atom(self.atom, unit=self.unit)            # Z-matrices -> Cartesian (bohr)
        syms = [sym for sym, _ in rows]
        kept = [i for i, sym in enumerate(syms) if not _is_dummy(sym)]
        if len(kept) < len(rows):                                         # drop dummy centres, keep the rest
            self.mol = gto.M(atom=[rows[i] for i in kept], basis=self.basis, charge=self.charge, spin=self.spin,
                             unit="Bohr", verbose=self.verbose, **self.mole_kwargs)
        else:
            self.mol = gto.M(atom=self.atom, basis=self.basis, charge=self.charge, spin=self.spin, unit=self.unit,
                             verbose=self.verbose, **self.mole_kwargs)
        mol = self.mol
        row2atom = {row: k for k, row in enumerate(kept)}                 # input row -> atom index of ``self.mol``
        real = [row for row in kept if not _is_ghost(syms[row])]
        self.atom_symbols, self.row2atom = syms, row2atom
        fragments = self.fragments
        if fragments is None:
            fragments = {i: (row,) for i, row in enumerate(real)}
        if not isinstance(fragments, dict):
            raise TypeError("fragments must be a dict {fragment index: atom indices}, e.g. {0: [0], 1: [1, 2]} "
                            "(fragments and atoms are numbered from 0)")
        if sorted(fragments) != list(range(len(fragments))):
            raise ValueError(f"fragment indices must be 0..{len(fragments) - 1}, got {sorted(fragments)}")
        fragments = {k: tuple(int(a) for a in np.atleast_1d(fragments[k])) for k in sorted(fragments)}
        used = sorted(a for f in fragments.values() for a in f)
        listed = [a for a in used if a in row2atom and a in real]
        if listed != used:
            bad = [f"{a} ({syms[a]})" if 0 <= a < len(syms) else f"{a} (out of range)" for a in used if a not in listed]
            raise ValueError(f"fragments list atoms that are not real atoms: {bad}; dummy ('X') and ghost atoms "
                             f"belong to no fragment (atoms: {list(enumerate(syms))})")
        if used != real:
            raise ValueError(f"fragments {fragments} must contain every real atom {real} exactly once")
        fcharge = self.fcharge
        if fcharge is None:
            fcharge = {}
        if not isinstance(fcharge, dict):                      # also accept one charge per fragment, in order
            fcharge = dict(enumerate(np.atleast_1d(fcharge)))
        bad = set(fcharge) - set(fragments)
        if bad:
            raise ValueError(f"fcharge refers to unknown fragment(s) {sorted(bad)}")
        fspin = self.fspin
        if fspin is None:
            fspin = {}
        if not isinstance(fspin, dict):                        # also accept one 2S per fragment, in order
            fspin = dict(enumerate(np.atleast_1d(fspin)))
        bad = set(fspin) - set(fragments)
        if bad:
            raise ValueError(f"fspin refers to unknown fragment(s) {sorted(bad)}")
        Zs = mol.atom_charges()
        frags = []
        for i, idx in fragments.items():
            idx = tuple(row2atom[a] for a in idx)
            Z = float(sum(Zs[a] for a in idx))
            frags.append(FragmentSpec(index=i, atoms=idx, Z=Z, nelec0=int(round(Z - fcharge.get(i, 0))), rows=fragments[i],
                                      twoS0=None if fspin.get(i) is None else int(fspin[i]), fcharge_given=i in fcharge))
        self._shells = {}
        self._geoms = {}
        self._cfg_cache = {}
        self.auto_charge, self.numbers = [], {}
        free, fixed, start = charge_plan(frags, self.ensembles)
        if free:
            self.auto_charge = free
            self.numbers = self._starting_numbers(frags, free, fixed, start)
        self.frags = build_members(frags, self.ensembles, mol=self.mol, shells=self._reference, numbers=self.numbers,
                                   cache=self._cfg_cache)
        nel = sum(f.nelec_avg for f in self.frags)
        if abs(nel - mol.nelectron) > 1e-8:
            raise ValueError(
                f"Fragment/ensemble electron count ({nel:g}) does not match the electron number of the "
                f"molecule ({mol.nelectron}). Set the fragment electron numbers with a charge ensemble "
                f"(e.g. ensembles={{'charge': {{0: 1.4, 1: 0.6}}}}) or, for ions without ensemble, with fcharge "
                f"(e.g. fcharge={{0: 1}} for HeH+ with fragments He+ and H).")
        self._fmoles = {}
        return self

    # ------------------------------------------------------------------ automatic electron numbers
    def mulliken_electrons(self, frags, xc="PBE", grid_level=2):
        """Mulliken electron number of every fragment (atoms of the fragment) from a Kohn-Sham calculation of the whole molecule."""
        from pyscf import dft
        mol = self.mol
        ks = (dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol))
        ks.xc, ks.verbose = xc, 0
        ks.grids.level = grid_level
        ks.max_cycle = 100
        ks.kernel()
        _, chg = ks.mulliken_pop(verbose=0)
        pop = mol.atom_charges() - np.asarray(chg)
        return {f.index: float(sum(pop[a] for a in f.atoms)) for f in frags}

    def _starting_numbers(self, frags, free, fixed, start):
        """Starting electron numbers of the free fragments: the given ones, else the Mulliken populations of a Kohn-Sham calculation
        of the molecule, scaled to the electrons that the other fragments leave (all numbers >= 0)."""
        remaining = self.mol.nelectron - fixed
        if remaining < -1e-9:
            raise ValueError("the fixed fragment electron numbers exceed the number of electrons of the molecule")
        guess = dict(start)
        if len(guess) < len(free):
            mull = self.mulliken_electrons(frags)
            for k in free:
                guess.setdefault(k, max(mull[k], 0.0))
        tot = sum(guess[k] for k in free)
        if tot <= 1e-12:
            guess = {k: remaining / len(free) for k in free}
        else:
            guess = {k: guess[k] * remaining / tot for k in free}
        return guess

    def set_charges(self, numbers, quiet=True):
        """Rebuild the ensemble members for new electron numbers of the automatic fragments (``{fragment: N}``), keeping the
        configuration weights ``omega`` of the states that exist before and after."""
        old = {}
        for f in self.frags:
            for m in f.members:
                if m.group is not None:
                    old.setdefault(m.group, {})[m.config.name] = m.omega
        for k in self.auto_charge:
            self.numbers[k] = float(numbers[k])
        build_members(self.frags, self.ensembles, mol=self.mol, shells=self._reference, numbers=self.numbers,
                      cache=self._cfg_cache, quiet=quiet)
        for f in self.frags:
            groups = {}
            for m in f.members:
                if m.group is not None:
                    groups.setdefault(m.group, []).append(m)
            for g, ms in groups.items():
                om = old.get(g)
                if om is not None and all(m.config.name in om for m in ms):
                    x = np.array([om[m.config.name] for m in ms])
                    if x.sum() > 0:
                        for m, o in zip(ms, x / x.sum()):
                            m.omega = float(o)
                            m.refresh()

    def _geometry(self, frag):
        """Symmetry analysis of the geometry of fragment ``frag`` (cached)."""
        if frag.index not in self._geoms:
            mol = self.mol
            self._geoms[frag.index] = symdet.FragmentGeometry([mol.atom_coord(i) for i in frag.atoms],
                                                              [mol.atom_symbol(i) for i in frag.atoms], self.sym_tol)
        return self._geoms[frag.index]

    def _reference(self, frag, N, full=False):
        """Shell information of fragment ``frag`` with ``N`` electrons: geometry first (no calculation if the point group has only
        one-dimensional irreps), the symmetric fractional-occupation reference calculation otherwise (or if ``full``)."""
        key = (frag.index, int(N), bool(full))
        if key not in self._shells:
            geo = self._geometry(frag)
            if geo.needs_reference or full:
                obj = Reference(self.mol, frag, N, self.basis, self.mole_kwargs, deg_tol=self.deg_tol, geometry=geo, sym_tol=self.sym_tol)
            else:
                obj = NonDegenerate(frag, N, geo)
            for note in obj.notes:
                warnings.warn(f"fragment {frag.index} ({N} electrons): {note}")
            self._shells[key] = obj
        return self._shells[key]

    def shells(self, frag, N=None, full=False):
        """Orbital shells of fragment ``frag`` (0-based) with ``N`` electrons (default: the neutral fragment, ``Z - fcharge``):
        the degenerate groups of orbitals that Hund's rule and the automatic configuration ensembles use.  ``print`` it to see
        them.  Fragments whose point group has only one-dimensional irreps are not computed (no degeneracy is possible) unless
        ``full=True``."""
        f = self.frags[frag]
        return self._reference(f, f.nelec0 if N is None else N, full)

    @property
    def nfrag(self):
        return len(self.frags)

    def member_mole(self, frag, na, nb):
        """Mole with all atoms (those outside the fragment are ghosts) for given (na, nb) of a fragment."""
        key = (frag.index, na, nb)
        if key not in self._fmoles:
            mol = self.mol
            atoms = []
            for i in range(mol.natm):
                sym = mol.atom_symbol(i)
                atoms.append((sym if i in frag.atoms or _is_ghost(sym) else "ghost-" + sym, tuple(mol.atom_coord(i))))
            self._fmoles[key] = gto.M(atom=atoms, basis=self.basis, unit="Bohr",
                                      charge=int(round(frag.Z - na - nb)), spin=na - nb,
                                      verbose=self.verbose, **self.mole_kwargs)
        return self._fmoles[key]

    def __repr__(self):
        if self.frags is None:
            return "FragMole(not built)"
        head = "" if not self.auto_charge else f"  (electron numbers of fragments {self.auto_charge} optimized: now {self.numbers})\n  "
        return "FragMole:\n  " + head + "\n  ".join(repr(f) for f in self.frags)


def M(**kwargs):
    """Build and return a :class:`FragMole` (analogous to ``pyscf.gto.M``)."""
    return FragMole(**kwargs).build()
