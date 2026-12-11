"""Statistical toolkit with circular-block bootstrap, FDR, hinge fits, and changepoints."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

BLOCK_LEN = 7
BOOT_N = 400
RNG = np.random.default_rng(20260101)


def _clean_pairs(*arrs):
    a = np.column_stack([np.asarray(x, dtype=float) for x in arrs])
    m = ~np.isnan(a).any(axis=1)
    return [a[m, i] for i in range(a.shape[1])], m


def block_indices(n: int, block_len: int = BLOCK_LEN, rng=None) -> np.ndarray:
    """Circular block bootstrap index sample of length n."""
    r = rng if rng is not None else RNG
    if n <= block_len:
        return r.integers(0, n, n)
    k = math.ceil(n / block_len)
    starts = r.integers(0, n, k)
    idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel() % n
    return idx[:n]


def hedges_g(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return None
    g = (a.mean() - b.mean()) / sp
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(g * j)


def cliffs_delta(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return None
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def bh_fdr(pvals: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg q-values; None stays None and is not counted."""
    idx = [i for i, p in enumerate(pvals) if p is not None and not (isinstance(p, float) and math.isnan(p))]
    m = len(idx)
    out: list[float | None] = [None] * len(pvals)
    if m == 0:
        return out
    order = sorted(idx, key=lambda i: pvals[i])  # type: ignore[arg-type, return-value]
    q_prev = 1.0
    qs = [0.0] * m
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        q = min(q_prev, float(pvals[i]) * m / rank)  # type: ignore[arg-type]
        qs[rank - 1] = q
        q_prev = q
    for rank, i in enumerate(order):
        out[i] = float(min(1.0, qs[rank]))
    return out


@dataclass
class Effect:
    n_exp: int
    n_ctl: int
    mean_exp: float
    mean_ctl: float
    diff: float
    pct: float | None
    ci: tuple[float, float]
    p: float
    g: float | None
    delta: float | None
    q: float | None = None
    boot: np.ndarray | None = field(default=None, repr=False)

    def ci_excludes_zero(self) -> bool:
        return (self.ci[0] > 0) or (self.ci[1] < 0)


def compare(y, exposed, n_boot: int = BOOT_N, block_len: int = BLOCK_LEN, rng=None) -> Effect | None:
    """Mean(y | exposed) - Mean(y | control) with circular-block-bootstrap CI and p-value."""
    y = np.asarray(y, float)
    e = np.asarray(exposed, float)
    m = ~np.isnan(y) & ~np.isnan(e)
    y, e = y[m], e[m].astype(bool)
    n_exp, n_ctl = int(e.sum()), int((~e).sum())
    if n_exp < 3 or n_ctl < 3:
        return None
    diff = float(y[e].mean() - y[~e].mean())
    n = len(y)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = block_indices(n, block_len, rng=rng)
        yb, eb = y[idx], e[idx]
        if eb.sum() < 2 or (~eb).sum() < 2:
            boots[b] = np.nan
            continue
        boots[b] = yb[eb].mean() - yb[~eb].mean()
    boots = boots[~np.isnan(boots)]
    if len(boots) < max(50, n_boot // 6):
        return None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    p = float(min(1.0, max(p, 1.0 / len(boots))))
    mc = float(y[~e].mean())
    return Effect(
        n_exp,
        n_ctl,
        float(y[e].mean()),
        mc,
        diff,
        (100 * diff / abs(mc)) if mc else None,
        (float(lo), float(hi)),
        p,
        hedges_g(y[e], y[~e]),
        cliffs_delta(y[e], y[~e]),
        boot=boots,
    )


def spearman_block(x, y, n_boot: int = 500, block_len: int = BLOCK_LEN, rng=None) -> dict | None:
    (xx, yy), _ = _clean_pairs(x, y)
    n = len(xx)
    if n < 8 or len(np.unique(xx)) < 3 or len(np.unique(yy)) < 2:
        return None
    rho = float(sps.spearmanr(xx, yy).statistic)
    if math.isnan(rho):
        return None
    boots = []
    for _ in range(n_boot):
        idx = block_indices(n, block_len, rng=rng)
        if len(np.unique(xx[idx])) < 3 or len(np.unique(yy[idx])) < 2:
            continue
        val = sps.spearmanr(xx[idx], yy[idx]).statistic
        if not math.isnan(val):
            boots.append(val)
    if len(boots) < 50:
        return {"rho": rho, "n": n, "ci": (None, None), "p": None}
    b_arr = np.asarray(boots)
    lo, hi = np.percentile(b_arr, [2.5, 97.5])
    p = float(min(1.0, max(2 * min((b_arr <= 0).mean(), (b_arr >= 0).mean()), 1 / len(b_arr))))
    return {"rho": rho, "n": n, "ci": (float(lo), float(hi)), "p": p}


def _hinge_design(x, c):
    return np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - c)])


def hinge_fit(x, y, grid: int = 35, n_boot: int = 150, block_len: int = BLOCK_LEN, rng=None) -> dict | None:
    """One-breakpoint piecewise-linear fit y = a + b1*x + b2*max(0, x-c)."""
    (xx, yy), _ = _clean_pairs(x, y)
    n = len(xx)
    if n < 25 or len(np.unique(xx)) < 6:
        return None
    lo, hi = np.percentile(xx, [12, 88])
    if hi <= lo:
        return None
    cands = np.linspace(lo, hi, grid)

    def best_c(xv, yv):
        best = (np.inf, None, None)
        for c in cands:
            X = _hinge_design(xv, c)
            beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            sse = float(((yv - X @ beta) ** 2).sum())
            if sse < best[0]:
                best = (sse, float(c), beta)
        return best

    sse_h, c, beta = best_c(xx, yy)
    if c is None or beta is None or sse_h <= 0:
        return None
    X1 = np.column_stack([np.ones_like(xx), xx])
    b1, *_ = np.linalg.lstsq(X1, yy, rcond=None)
    sse_l = float(((yy - X1 @ b1) ** 2).sum())
    if sse_l <= 0:
        return None
    bic_l = n * math.log(sse_l / n) + 2 * math.log(n)
    bic_h = n * math.log(sse_h / n) + 4 * math.log(n)
    cs = []
    for _ in range(n_boot):
        idx = block_indices(n, block_len, rng=rng)
        _, cb, _ = best_c(xx[idx], yy[idx])
        if cb is not None:
            cs.append(cb)
    cs_arr = np.asarray(cs)
    return {
        "n": n,
        "break": float(c),
        "break_ci": (float(np.percentile(cs_arr, 5)), float(np.percentile(cs_arr, 95))) if len(cs_arr) else (None, None),
        "slope_below": float(beta[1]),
        "slope_above": float(beta[1] + beta[2]),
        "bic_gain": float(bic_l - bic_h),
        "linear_slope": float(b1[1]),
        "r_linear": float(np.corrcoef(xx, yy)[0, 1]) if np.std(xx) > 0 and np.std(yy) > 0 else 0.0,
        "fit": lambda xv: _hinge_design(np.asarray(xv, float), c) @ beta,
    }


def binned(x, y, edges, labels=None, rng=None) -> list[dict]:
    r = rng if rng is not None else RNG
    (xx, yy), _ = _clean_pairs(x, y)
    out = []
    for i in range(len(edges) - 1):
        m = (xx >= edges[i]) & (xx < edges[i + 1])
        v = yy[m]
        lab = labels[i] if labels else f"{edges[i]}-{edges[i + 1]}"
        if len(v) == 0:
            out.append({"bin": lab, "n": 0, "mean": None, "ci": (None, None)})
            continue
        bs = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(300)]) if len(v) >= 3 else np.array([v.mean()])
        out.append({
            "bin": lab,
            "n": int(len(v)),
            "mean": float(v.mean()),
            "ci": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
            "median": float(np.median(v)),
        })
    return out


def changepoints(y, min_seg: int = 28, max_cp: int = 8, penalty_mult: float = 3.0) -> list[int]:
    """Binary segmentation for shifts in mean."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * min_seg:
        return []
    mad = float(np.median(np.abs(y - np.median(y))) * 1.4826) or (float(y.std()) or 1.0)
    pen = penalty_mult * math.log(n) * mad ** 2
    cps: list[int] = []

    def sse(seg):
        return float(((seg - seg.mean()) ** 2).sum()) if len(seg) else 0.0

    def split(lo, hi):
        seg = y[lo:hi]
        if len(seg) < 2 * min_seg:
            return
        base = sse(seg)
        cs = np.cumsum(seg)
        cs2 = np.cumsum(seg ** 2)
        best, best_k = 0.0, None
        for k in range(min_seg, len(seg) - min_seg):
            l_sse = cs2[k - 1] - cs[k - 1] ** 2 / k
            r_n = len(seg) - k
            r_sum = cs[-1] - cs[k - 1]
            r_sse = (cs2[-1] - cs2[k - 1]) - r_sum ** 2 / r_n
            gain = base - (l_sse + r_sse)
            if gain > best:
                best, best_k = gain, k
        if best_k is not None and best > pen and len(cps) < max_cp:
            cps.append(lo + best_k)
            split(lo, lo + best_k)
            split(lo + best_k, hi)

    split(0, n)
    return sorted(cps)


def robust_z(x, baseline) -> float | None:
    b = np.asarray(baseline, float)
    b = b[~np.isnan(b)]
    if len(b) < 10 or x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    med = np.median(b)
    mad = np.median(np.abs(b - med)) * 1.4826
    if mad == 0:
        mad = b.std() or 1.0
    return float((x - med) / mad)


def confidence(eff: Effect | None, min_n: int = 10) -> str:
    """Honest confidence label: high / medium / lead / null / none."""
    if eff is None:
        return "none"
    n = min(eff.n_exp, eff.n_ctl)
    q = eff.q if eff.q is not None else eff.p
    if n >= 15 and q is not None and q < 0.05 and eff.ci_excludes_zero():
        return "high"
    if n >= min_n and q is not None and q < 0.10 and eff.ci_excludes_zero():
        return "medium"
    if n >= 5 and eff.ci_excludes_zero():
        return "lead"
    return "null"
