"""Point-group analysis of fragment geometries (tolerances in bohr) and symmetry-adapted splitting of degenerate orbital groups.

Two jobs for the automatic shells of :mod:`f4b.shells`:

1. **Decide from the geometry, before any calculation, whether degeneracy can occur.**  Orbitals are degenerate *by symmetry*
   only if the point group has an irreducible representation of dimension > 1, which happens exactly when some operation is
   not an involution (``R @ R != 1``: a rotation by 120 degrees, a ``S4``, ...).  Groups whose operations are all involutions
   (C1, Cs, Ci, C2, C2v, C2h, D2, D2h) have only one-dimensional real irreps, so the shell calculation can be skipped.
   Atoms (``SO(3)``) and linear molecules (``C_inf v``, ``D_inf h``) always have degenerate shells.
2. **Check and refine the energy-based groups of a symmetric reference calculation.**  The AO representation of the
   operations (``A(R r) = A(r) U``) gives the matrices ``M_g = C^T S U_g C`` of an orbital group.  A random combination of the
   class sums is a scalar on each irrep, so its eigenspaces split an accidental cluster into its irreps; the character norm gives
   the multiplicity of accidentally repeated irreps.

Linear molecules are represented by the finite groups ``C_M`` (rotations by ``2 pi k / M``, ``M = 12``: pi, delta, phi... pairs) with
the inversion if centrosymmetric; atoms are only checked with rotation characters (``chi_l(phi) = sin((2l+1) phi/2) / sin(phi/2)``).
"""
import numpy as np
from pyscf.dft import numint

from .symmetry import point_group_operations

TIGHT = 1e-7            # tolerance for "exactly symmetric"
M_AXIAL = 12            # rotations used for the axial group of linear molecules
CLUSTER_GAP = 5e-3      # separation of the class-sum eigenvalues of different irreps


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _nearest_orthogonal(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def _dedupe(ops, n):
    seen, out = set(), []
    for R, perm in ops:
        key = (tuple(perm), tuple(np.round(R, 1).ravel() + 0.0))
        if key not in seen:
            seen.add(key)
            out.append((R, perm))
    if not any(list(perm) == list(range(n)) and np.abs(R - np.eye(3)).max() < 0.5 for R, perm in out):
        out.insert(0, (np.eye(3), list(range(n))))
    return out


class Classification:
    """What the geometry says: ``kind`` is 'atom', 'linear' or 'molecule' (finite point group with operations ``ops``)."""

    def __init__(self, kind, ops=None, axis=None, centro=False, closed=True):
        self.kind, self.ops, self.axis, self.centro = kind, ops, axis, centro
        self.closed = closed                 # the operations form a group (False: the geometry is noisier than the tolerance)

    @property
    def order(self):
        return len(self.ops) if self.kind == "molecule" else None

    @property
    def degenerate(self):
        """True if symmetry requires degenerate orbitals (irreps of dimension > 1)."""
        if self.kind != "molecule":
            return True
        return any(np.abs(R @ R - np.eye(3)).max() > 0.5 for R, _ in self.ops)

    def signature(self):
        return (self.kind, self.order)

    def describe(self):
        if self.kind == "atom":
            return "atom (spherical)"
        if self.kind == "linear":
            return "linear (" + ("D_inf_h" if self.centro else "C_inf_v") + ")"
        return f"point group of order {self.order}" + (" with degenerate irreps" if self.degenerate else " (only 1-dimensional irreps)")


def classify(X, symbols, tol):
    X = np.asarray(X, float)
    n = len(X)
    if n == 1:
        return Classification("atom")
    Y = X - X.mean(axis=0)
    axis = np.linalg.svd(Y, full_matrices=False)[2][0]
    if np.linalg.norm(Y - np.outer(Y @ axis, axis), axis=1).max() < 10 * tol:
        t = Y @ axis
        centro = all(any(symbols[j] == symbols[i] and abs(t[j] + t[i]) < 10 * tol for j in range(n)) for i in range(n))
        return Classification("linear", axis=axis, centro=centro)
    ops = _dedupe(point_group_operations(X, symbols, tol, scaled=True), n)
    closed = is_group([_nearest_orthogonal(R) for R, _ in ops], tol=0.1)
    return Classification("molecule", ops=ops, closed=closed)


def symmetrize(X, cls):
    """Coordinates symmetrized with the operations of ``cls`` (atoms are left alone; linear molecules are put on their axis)."""
    X = np.asarray(X, float)
    c = X.mean(axis=0)
    Y = X - c
    if cls.kind == "atom":
        return X.copy()
    if cls.kind == "linear":
        return c + np.outer(Y @ cls.axis, cls.axis)
    out = np.zeros_like(Y)
    for R, perm in cls.ops:
        out += Y[perm] @ _nearest_orthogonal(R)
    return c + out / len(cls.ops)


class FragmentGeometry:
    """Symmetry information of one fragment (atoms ``X`` in bohr), with the tiers used to decide.

    ``needs_reference``: the energy-based shell calculation is needed (degenerate irreps, or inconclusive geometry).
    ``near_higher``: no degeneracy within ``sym_tol`` but a higher symmetry exists within ``10 * sym_tol`` (inconclusive).
    ``not_a_group``: the operations found within ``sym_tol`` are not closed under multiplication (geometry noisier than ``sym_tol``).
    ``exact``: the symmetry within ``sym_tol`` is also exact to 1e-7 bohr; otherwise ``X_sym`` is a symmetrized copy.
    """

    def __init__(self, X, symbols, sym_tol=2e-3):
        self.X = np.asarray(X, float)
        self.symbols = list(symbols)
        self.sym_tol = sym_tol
        self.nominal = classify(self.X, self.symbols, sym_tol)
        self.tight = classify(self.X, self.symbols, TIGHT)
        self.wide = classify(self.X, self.symbols, 10 * sym_tol)
        self.exact = self.tight.signature() == self.nominal.signature()
        self.near_higher = (not self.nominal.degenerate) and self.wide.degenerate
        self.not_a_group = not self.nominal.closed
        self.inconclusive = self.near_higher or self.not_a_group
        self.needs_reference = self.nominal.degenerate or self.inconclusive
        self.X_sym = None
        self.notes = []
        if self.not_a_group:
            self.notes.append(f"the operations found within sym_tol = {sym_tol:g} bohr do not form a group: the geometry is noisier than the "
                              f"tolerance (it is within {10 * sym_tol:g} bohr of {self.wide.describe()}); the symmetry is inconclusive and the "
                              "orbital energies decide. Increase sym_tol if the fragment should be symmetric")
        elif self.near_higher:
            self.notes.append(f"the geometry has no symmetry-required degeneracy within sym_tol = {sym_tol:g} bohr ({self.nominal.describe()}), "
                              f"but is within {10 * sym_tol:g} bohr of a more symmetric one ({self.wide.describe()}): the classification is "
                              "inconclusive; the orbital energies decide (a split pair is not treated as degenerate). Increase sym_tol if the "
                              "fragment should be symmetric")
        elif self.nominal.degenerate and self.nominal.kind != "atom" and not self.exact:
            Xs = self._symmetrized()
            if Xs is not None:
                self.X_sym = Xs
                disp = np.abs(Xs - self.X).max()
                if disp > 1e-6:
                    self.notes.append(f"the geometry is symmetric ({self.nominal.describe()}) only within {disp:.1e} bohr; the shell analysis "
                                      "uses the symmetrized geometry")
            else:
                self.notes.append("the geometry could not be symmetrized; the orbital energies alone decide the degeneracies")

    def _symmetrized(self):
        """Symmetrized coordinates, refined until the symmetry is exact (the operations found for a noisy geometry are
        approximate, so one averaging leaves an error of order noise^2); None if that does not converge."""
        Xs, cls = self.X, self.nominal
        for it in range(6):
            Xs = symmetrize(Xs, cls)
            if classify(Xs, self.symbols, TIGHT).signature() == self.nominal.signature():
                return Xs
            cls = classify(Xs, self.symbols, self.sym_tol / 4 ** (it + 1))
            if cls.signature() != self.nominal.signature() or not cls.closed:
                return None
        return None

    @property
    def reference_coords(self):
        return self.X if self.X_sym is None else self.X_sym

    def operations(self):
        """Operation matrices (3x3, exact for the reference geometry) and the centre they act about, or ``(None, centre)``."""
        Xr = self.reference_coords
        centre = Xr.mean(axis=0)
        cls = classify(Xr, self.symbols, TIGHT)
        if self.inconclusive:
            return None, centre
        if cls.kind == "molecule":
            if self.nominal.kind != "molecule" or cls.order != self.nominal.order:
                return None, centre
            return [_nearest_orthogonal(R) for R, _ in cls.ops], centre
        if cls.kind == "linear":
            rots = [rotation(cls.axis, 2.0 * np.pi * k / M_AXIAL) for k in range(M_AXIAL)]
            return rots + ([-R for R in rots] if cls.centro else []), centre
        return None, centre

    def __repr__(self):
        return f"<FragmentGeometry {self.nominal.describe()}; needs_reference={self.needs_reference}; exact={self.exact}>"


def random_rotations(angles=(1.0, 1.7), seed=11):
    rng = np.random.RandomState(seed)
    return [rotation(rng.normal(size=3), a) for a in angles]


def ao_transforms(mol, Rs, centre):
    """AO matrices ``U`` with ``A(R r) = A(r) U`` for every rotation/operation ``R`` (about ``centre``), or None if the
    least-squares transformation is not exact (incomplete shells / not a symmetry)."""
    rng = np.random.RandomState(7)
    X = mol.atom_coords()
    npts = max(6 * mol.nao, 300)
    pts = X[rng.randint(0, len(X), npts)] + rng.normal(scale=1.2, size=(npts, 3))
    A0 = numint.eval_ao(mol, pts)
    S = mol.intor("int1e_ovlp")
    out = []
    for R in Rs:
        A1 = numint.eval_ao(mol, (pts - centre) @ R.T + centre)
        U = np.linalg.lstsq(A0, A1, rcond=None)[0]
        if np.abs(A0 @ U - A1).max() > 1e-6 or np.abs(U.T @ S @ U - S).max() > 1e-5:
            return None
        out.append(U)
    return out


def is_group(Rs, tol=1e-3):
    """True if the operations are closed under multiplication and inversion (within ``tol``)."""
    A = np.array(Rs)

    def found(R):
        return np.abs(A - R).max(axis=(1, 2)).min() < tol

    return all(found(A[g].T) for g in range(len(A))) and all(found(A[g] @ A[h]) for g in range(len(A)) for h in range(len(A)))


def real_classes(Rs, tol=1e-3):
    """Class label of every operation, merging a class with its inverse class (real irreps); None if ``Rs`` is not a group."""
    A = np.array(Rs)
    n = len(A)

    def find(R):
        d = np.abs(A - R).max(axis=(1, 2))
        k = int(np.argmin(d))
        return k if d[k] < tol else None

    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for g in range(n):
        for other in [find(A[g].T)] + [find(A[h] @ A[g] @ A[h].T) for h in range(n)]:
            if other is None:
                return None
            parent[root(other)] = root(g)
    roots = sorted({root(g) for g in range(n)})
    return [roots.index(root(g)) for g in range(n)]


def split_group(C, eps, S, Us, classes):
    """Symmetry-adapt the orbital group ``C`` (nao x d, energies ``eps``).

    Returns ``(blocks, ok)``: a list of ``(C_i, eps_i)`` (each block one set of degenerate orbitals: one irrep) or
    ``(None, False)`` if the span of ``C`` is not invariant under the operations."""
    d = C.shape[1]
    M = [C.T @ (S @ (U @ C)) for U in Us]
    if max(np.abs(Mg.T @ Mg - np.eye(d)).max() for Mg in M) > 5e-2:
        return None, False
    w = np.random.RandomState(3).uniform(0.5, 1.5, max(classes) + 1)
    K = sum(w[cl] * Mg for cl, Mg in zip(classes, M)) / len(M)
    lam, V = np.linalg.eigh(0.5 * (K + K.T))
    cuts = [0] + [i for i in range(1, d) if lam[i] - lam[i - 1] > CLUSTER_GAP] + [d]
    blocks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        Vc = V[:, a:b]
        D = b - a
        norm = np.sum(np.abs([np.trace(Vc.T @ Mg @ Vc) for Mg in M]) ** 2) / len(M)
        options = [(abs(np.sqrt(norm) - round(np.sqrt(norm))), max(1, int(round(np.sqrt(norm))))),             # real-type irrep
                   (abs(np.sqrt(norm / 2) - round(np.sqrt(norm / 2))), max(1, int(round(np.sqrt(norm / 2)))))]   # complex pair
        m = min(options)[1]
        if D % m:
            m = 1
        dim = D // m
        H = Vc.T @ np.diag(eps) @ Vc
        if m == 1:
            blocks.append((C @ Vc, np.diag(H).copy()))
            continue
        e, W = np.linalg.eigh(0.5 * (H + H.T))                       # repeated irrep: separate the copies by energy
        for i in range(0, D, dim):
            Wi = W[:, i:i + dim]
            blocks.append((C @ (Vc @ Wi), np.einsum("ik,ik->k", Wi, H @ Wi)))
    return blocks, True


def atomic_shell_ok(C, S, Us, angles, d):
    """Rotation characters of a group of ``d`` orbitals of a spherical atom must be those of one l = (d-1)/2 shell."""
    if d % 2 == 0:
        return False
    for U, a in zip(Us, angles):
        chi = np.trace(C.T @ (S @ (U @ C)))
        if abs(chi - np.sin(d * a / 2.0) / np.sin(a / 2.0)) > 0.1:
            return False
    return True
