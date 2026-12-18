"""Optimization of the fragment electron numbers (automatic charge ensemble).

The sum of the fragment energies ``E_f`` is minimized over the electron numbers ``N_alpha`` as well (``sum N_alpha`` fixed).  With
``Et_alpha(N)`` the fragment energy that includes the partition potential, ``dE_f/dN_alpha = dEt_alpha/dN_alpha = -chi_alpha``, where
``chi_alpha`` is the electronegativity of the fragment (Zhang & Wasserman, J. Chem. Phys. 156, 224113): at the minimum all the
electronegativities are equal.  In the ensemble construction ``Et_alpha(N)`` is piecewise linear between the integers, so for a
fractional ``N_alpha`` in ``(p, p+1)``

    g_alpha = dEt/dN = Et(p+1) - Et(p) = -chi_alpha ,

where ``Et(n)`` is the SCF energy of the members with ``n`` electrons (averaged over their configuration states).  At an integer
``p`` the energy has a cusp (left slope ``Et(p) - Et(p-1)``, right slope ``Et(p+1) - Et(p)``): the minimum may sit exactly there,
which happens when a common level ``lam`` lies between the two slopes of every fragment that is at an integer.  :func:`kkt_step`
finds ``lam`` and the electron flow that goes down the gradient, with the fragments that are stuck at a cusp kept fixed.
"""
import numpy as np

INF = np.inf
INT_TOL = 1e-9


def is_integer(N):
    return abs(N - round(N)) < INT_TOL


def group_energies(members, items):
    """SCF energies (partition potential included) of the members with each electron number, averaged over the configuration
    states with their weights ``omega``: ``{n: Et(n)}``."""
    tot, w = {}, {}
    for m, it in zip(members, items):
        rel = m.omega if m.group is not None else 1.0
        n = m.nelec
        tot[n] = tot.get(n, 0.0) + rel * it["Ep"]
        w[n] = w.get(n, 0.0) + rel
    return {n: tot[n] / w[n] for n in tot if w[n] > 0}


def slopes(N, Eg):
    """Left and right slopes of the energy at the electron number ``N`` from the energies ``Eg`` of the integers: for a fractional
    ``N`` both are ``Et(p+1) - Et(p)``; at an integer ``p`` the left slope is ``-inf`` for ``p = 0`` (no electrons can be removed) and
    the right slope ``+inf`` when the member with ``p + 1`` electrons does not exist (more electrons than the molecule has)."""
    if is_integer(N):
        p = int(round(N))
        left = Eg[p] - Eg[p - 1] if p >= 1 else -INF
        right = Eg[p + 1] - Eg[p] if (p + 1) in Eg else INF
        return left, right
    lo = int(np.floor(N))
    g = Eg[lo + 1] - Eg[lo]
    return g, g


def kkt_step(N, gl, gr):
    """Common level and electron flow from the slopes.

    ``N``, ``gl``, ``gr``: dicts ``{fragment: value}`` (electron numbers and left/right slopes of ``Et``).  Returns ``(d, lam, err,
    stuck)``: the direction ``d_alpha = -(s_alpha - lam)`` (sums to zero; ``s_alpha`` is the slope on the side the fragment moves to),
    the level ``lam`` (the common electronegativity is ``-lam``), the largest violation ``err = max |s_alpha - lam|`` of the equalization
    and the set of fragments held at an integer cusp (``gl <= lam <= gr``).
    """
    free = list(N)
    integer = {k: is_integer(N[k]) for k in free}
    stuck = set()
    lam = 0.0
    s = {}
    for _ in range(4 * len(free) + 4):
        moving = [k for k in free if k not in stuck]
        if not moving:
            lo, hi = max(gl[k] for k in free), min(gr[k] for k in free)
            if lo <= hi + 1e-12:
                lam = lo if np.isfinite(lo) else hi
                return {k: 0.0 for k in free}, lam, 0.0, set(free)
            stuck = set()
            continue

        def mid(k):
            a, b = gl[k], gr[k]
            return b if not np.isfinite(a) else (a if not np.isfinite(b) else 0.5 * (a + b))

        s = {k: (mid(k) if integer[k] else gl[k]) for k in moving}
        lam = float(np.mean(list(s.values())))
        for _ in range(8):
            for k in moving:
                if integer[k]:
                    s[k] = gl[k] if lam < gl[k] else (gr[k] if lam > gr[k] else lam)
            new = float(np.mean(list(s.values())))
            if abs(new - lam) < 1e-14:
                break
            lam = new
        inside = [k for k in moving if integer[k] and gl[k] <= lam <= gr[k]]
        if inside:
            stuck.add(inside[0])
            continue
        released = [k for k in stuck if not (gl[k] <= lam <= gr[k])]
        if released:
            stuck -= set(released)
            continue
        break
    d = {k: 0.0 for k in free}
    for k in free:
        if k not in stuck:
            d[k] = -(s[k] - lam)
    err = max([abs(s[k] - lam) for k in free if k not in stuck] + [0.0])
    return d, lam, err, stuck


def limit_step(N, dN, total, maxstep):
    """Scale the step ``dN`` so that no electron number leaves ``[0, total]``, none moves more than ``maxstep`` or crosses an integer
    (it stops at the integer: the cusp is examined in the next iteration).  Returns the new numbers (integers snapped)."""
    alpha = 1.0
    big = max([abs(v) for v in dN.values()] + [0.0])
    if big > maxstep:
        alpha = maxstep / big
    for k, v in dN.items():
        if abs(v) < 1e-14:
            continue
        x = N[k]
        if v > 0:
            nxt = (int(round(x)) + 1) if is_integer(x) else int(np.ceil(x))
            alpha = min(alpha, (min(nxt, total) - x) / v)
        else:
            nxt = (int(round(x)) - 1) if is_integer(x) else int(np.floor(x))
            alpha = min(alpha, (max(nxt, 0) - x) / v)
    alpha = max(alpha, 0.0)
    new = {}
    for k in N:
        x = N[k] + alpha * dN.get(k, 0.0)
        new[k] = float(round(x)) if abs(x - round(x)) < 1e-8 else float(x)
    return new


class ChargeOptimizer:
    """State of the electron-number optimization: step size with oscillation control and a record of the iterations."""

    def __init__(self, total, gamma=0.3, maxstep=0.25, gamma_min=0.01):
        self.total, self.gamma0, self.gamma, self.maxstep, self.gamma_min = total, gamma, gamma, maxstep, gamma_min
        self._prev = None
        self.history = []

    def update(self, N, gl, gr):
        d, lam, err, stuck = kkt_step(N, gl, gr)
        flips = False
        if self._prev is not None:
            flips = any(d[k] * self._prev.get(k, 0.0) < 0 and abs(d[k]) > 1e-4 and abs(self._prev[k]) > 1e-4 for k in d)
        self.gamma = max(self.gamma_min, 0.5 * self.gamma) if flips else min(self.gamma0, 1.1 * self.gamma)
        self._prev = dict(d)
        new = limit_step(N, {k: self.gamma * v for k, v in d.items()}, self.total, self.maxstep)
        info = dict(lam=lam, err=err, stuck=sorted(stuck), gamma=self.gamma, N=dict(new),
                    dN=max([abs(new[k] - N[k]) for k in N] + [0.0]))
        self.history.append(info)
        return new, info
