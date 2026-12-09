"""Project Aura v2 — statistics toolkit (guard rails live here).

- block bootstrap (circular, block length ~7 days) for CIs on differences / correlations / slopes,
  because consecutive nights are autocorrelated and an i.i.d. bootstrap overstates certainty
- Benjamini-Hochberg FDR across every test a module runs (and again across the headline list)
- effect sizes: raw difference, % of control mean, Hedges g, Cliff's delta
- hinge (one-breakpoint piecewise) fit for personal thresholds, with bootstrap CI on the breakpoint
- binary-segmentation changepoints on a robustly scaled series
- robust z-scores against a trailing baseline (median / MAD)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

from . import config

RNG = np.random.default_rng(20261115)


# ------------------------------------------------------------------ helpers
def _clean_pairs(*arrs):
    a = np.column_stack([np.asarray(x, dtype=float) for x in arrs])
    m = ~np.isnan(a).any(axis=1)
    return [a[m, i] for i in range(a.shape[1])], m


def block_indices(n: int, block_len: int | None = None, rng=RNG) -> np.ndarray:
    """Circular block bootstrap index sample of length n."""
    if block_len is None:
        block_len = config.BLOCK_LEN
    if n <= block_len:
        return rng.integers(0, n, n)
    k = math.ceil(n / block_len)
    starts = rng.integers(0, n, k)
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
    order = sorted(idx, key=lambda i: pvals[i])
    q_prev = 1.0
    qs = [0.0] * m
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        q = min(q_prev, pvals[i] * m / rank)
        qs[rank - 1] = q
        q_prev = q
    for rank, i in enumerate(order):
        out[i] = float(min(1.0, qs[rank]))
    return out


# ------------------------------------------------------------------ core comparison
@dataclass
class Effect:
    n_exp: int
    n_ctl: int
    mean_exp: float
    mean_ctl: float
    diff: float                      # exp - ctl
    pct: float | None                # diff / |mean_ctl| * 100
    ci: tuple[float, float]
    p: float
    g: float | None
    delta: float | None
    q: float | None = None
    boot: np.ndarray | None = field(default=None, repr=False)

    def ci_excludes_zero(self) -> bool:
        return (self.ci[0] > 0) or (self.ci[1] < 0)


def compare(y, exposed, n_boot: int | None = None, block_len: int | None = None) -> Effect | None:
    """Mean(y | exposed) - Mean(y | control) with a circular-block-bootstrap CI and p.

    y, exposed are time-ordered arrays (NaN allowed in y; exposed is bool with NaN -> excluded).
    The bootstrap resamples whole blocks of consecutive days so that the exposure and outcome
    keep their joint autocorrelation structure.
    """
    if n_boot is None:
        n_boot = config.BOOT_N
    if block_len is None:
        block_len = config.BLOCK_LEN
    y = np.asarray(y, float)
    e = np.asarray(exposed, float)
    m = ~np.isnan(y) & ~np.isnan(e)
    y, e = y[m], e[m].astype(bool)
    n_exp, n_ctl = int(e.sum()), int((~e).sum())
    if n_exp < 3 or n_ctl < 3:
        return None
    diff = float(y[e].mean() - y[~e].mean())
    n = len(y)
    boots_parts: list[np.ndarray] = []
    batch_size = min(n_boot, 500)
    k = math.ceil(n / block_len) if n > block_len else 1
    offsets = np.arange(block_len)
    done = 0
    while done < n_boot:
        bsz = min(batch_size, n_boot - done)
        if n <= block_len:
            idx = RNG.integers(0, n, size=(bsz, n))
        else:
            starts = RNG.integers(0, n, size=(bsz, k))
            idx = (starts[:, :, None] + offsets[None, None, :]).reshape(bsz, k * block_len)[:, :n] % n
        yb = y[idx]
        eb = e[idx]
        n1 = eb.sum(axis=1)
        n0 = n - n1
        ok = (n1 >= 2) & (n0 >= 2)
        sum1 = np.where(eb, yb, 0.0).sum(axis=1)
        sum0 = yb.sum(axis=1) - sum1
        with np.errstate(divide="ignore", invalid="ignore"):
            bdiff = np.where(ok, sum1 / np.where(ok, n1, 1) - sum0 / np.where(ok, n0, 1), np.nan)
        boots_parts.append(bdiff)
        done += bsz
    boots = np.concatenate(boots_parts)
    boots = boots[~np.isnan(boots)]
    if len(boots) < min(100, max(10, n_boot // 2)):
        return None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # bootstrap p-value: two-sided, share of the resampled distribution on the far side of 0
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    p = float(min(1.0, max(p, 1.0 / len(boots))))
    mc = float(y[~e].mean())
    return Effect(n_exp, n_ctl, float(y[e].mean()), mc, diff, (100 * diff / abs(mc)) if mc else None,
                  (float(lo), float(hi)), p, hedges_g(y[e], y[~e]), cliffs_delta(y[e], y[~e]), boot=boots)


def spearman_block(x, y, n_boot: int | None = None, block_len: int | None = None) -> dict | None:
    if n_boot is None:
        n_boot = min(1000, config.BOOT_N)
    if block_len is None:
        block_len = config.BLOCK_LEN
    (xx, yy), m = _clean_pairs(x, y)
    n = len(xx)
    if n < 8:
        return None
    rho = float(sps.spearmanr(xx, yy).statistic)
    boots = []
    for _ in range(n_boot):
        idx = block_indices(n, block_len)
        if len(np.unique(xx[idx])) < 3:
            continue
        boots.append(sps.spearmanr(xx[idx], yy[idx]).statistic)
    boots = np.asarray([b for b in boots if not np.isnan(b)])
    if len(boots) < min(100, max(10, n_boot // 2)):
        return {"rho": rho, "n": n, "ci": (None, None), "p": None}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(min(1.0, max(2 * min((boots <= 0).mean(), (boots >= 0).mean()), 1 / len(boots))))
    return {"rho": rho, "n": n, "ci": (float(lo), float(hi)), "p": p}


# ------------------------------------------------------------------ personal thresholds
def _hinge_design(x, c):
    return np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - c)])


def hinge_fit(x, y, grid: int = 40, n_boot: int | None = None, block_len: int | None = None) -> dict | None:
    """One-breakpoint piecewise-linear fit y = a + b1*x + b2*max(0, x-c).

    Returns the breakpoint c (with bootstrap CI), slopes below/above, the BIC gain versus a
    straight line (positive = the bend is supported) and the fitted means at a few x values.
    """
    if n_boot is None:
        n_boot = min(400, config.BOOT_N)
    if block_len is None:
        block_len = config.BLOCK_LEN
    (xx, yy), _ = _clean_pairs(x, y)
    n = len(xx)
    if n < 25:
        return None
    lo, hi = np.percentile(xx, [12, 88])
    cands = np.linspace(lo, hi, grid)

    def best_c(xv, yv):
        nv = len(xv)
        xm = float(xv.mean())
        ym = float(yv.mean())
        xc = xv - xm
        yc = yv - ym
        h = np.maximum(0.0, xv[:, None] - cands[None, :])  # (n, G)
        hc = h - h.mean(axis=0, keepdims=True)
        # Centered 2x2 normal equations for [xc, hc] -> yc (intercept recovered from means)
        sxx = float(np.dot(xc, xc))
        sxy = float(np.dot(xc, yc))
        syy = float(np.dot(yc, yc))
        sxh = xc @ hc
        shh = (hc * hc).sum(axis=0)
        shy = yc @ hc
        det = sxx * shh - sxh * sxh
        valid = det > 1e-12 * max(sxx, 1.0) * np.maximum(shh, 1.0)
        if not np.any(valid):
            # Fallback to lstsq if degenerate
            best = (np.inf, None, None)
            for c_val in cands:
                X = _hinge_design(xv, c_val)
                beta_v, *_ = np.linalg.lstsq(X, yv, rcond=None)
                sse_v = float(((yv - X @ beta_v) ** 2).sum())
                if sse_v < best[0]:
                    best = (sse_v, float(c_val), beta_v)
            return best
        b1_v = (shh[valid] * sxy - sxh[valid] * shy[valid]) / det[valid]
        b2_v = (sxx * shy[valid] - sxh[valid] * sxy) / det[valid]
        # Exact SSE for each valid candidate via quadratic form reduction
        sse_valid = syy - (b1_v * sxy + b2_v * shy[valid])
        best_j = int(np.argmin(sse_valid))
        valid_idx = np.flatnonzero(valid)
        win_i = int(valid_idx[best_j])
        c_win = float(cands[win_i])
        b1_w = float(b1_v[best_j])
        b2_w = float(b2_v[best_j])
        b0_w = ym - b1_w * xm - b2_w * float(h[:, win_i].mean())
        beta_w = np.array([b0_w, b1_w, b2_w], dtype=float)
        X_win = _hinge_design(xv, c_win)
        sse_win = float(((yv - X_win @ beta_w) ** 2).sum())
        return (sse_win, c_win, beta_w)

    sse_h, c, beta = best_c(xx, yy)
    X1 = np.column_stack([np.ones_like(xx), xx])
    b1, *_ = np.linalg.lstsq(X1, yy, rcond=None)
    sse_l = float(((yy - X1 @ b1) ** 2).sum())
    bic_l = n * math.log(sse_l / n) + 2 * math.log(n)
    bic_h = n * math.log(sse_h / n) + 4 * math.log(n)      # 3 betas + breakpoint
    cs = []
    for _ in range(n_boot):
        idx = block_indices(n, block_len)
        _, cb, _ = best_c(xx[idx], yy[idx])
        if cb is not None:
            cs.append(cb)
    cs = np.asarray(cs)
    return {
        "n": n, "break": float(c), "break_ci": (float(np.percentile(cs, 5)), float(np.percentile(cs, 95))) if len(cs) else (None, None),
        "slope_below": float(beta[1]), "slope_above": float(beta[1] + beta[2]),
        "bic_gain": float(bic_l - bic_h), "linear_slope": float(b1[1]),
        "r_linear": float(np.corrcoef(xx, yy)[0, 1]),
        "fit": lambda xv: _hinge_design(np.asarray(xv, float), c) @ beta,
    }


def binned(x, y, edges, labels=None) -> list[dict]:
    """Mean of y per x-bin with a plain (iid) bootstrap CI and n. Bins are for display."""
    (xx, yy), _ = _clean_pairs(x, y)
    out = []
    for i in range(len(edges) - 1):
        m = (xx >= edges[i]) & (xx < edges[i + 1])
        v = yy[m]
        if len(v) == 0:
            out.append({"bin": labels[i] if labels else f"{edges[i]}-{edges[i+1]}", "n": 0, "mean": None, "ci": (None, None)})
            continue
        bs = np.array([v[RNG.integers(0, len(v), len(v))].mean() for _ in range(500)]) if len(v) >= 3 else np.array([v.mean()])
        out.append({"bin": labels[i] if labels else f"{edges[i]}-{edges[i+1]}", "n": int(len(v)), "mean": float(v.mean()),
                    "ci": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), "median": float(np.median(v))})
    return out


# ------------------------------------------------------------------ regimes
def changepoints(y, min_seg: int = 28, max_cp: int = 8, penalty_mult: float = 3.0) -> list[int]:
    """Binary segmentation for shifts in mean. y is a (NaN-interpolated) series.

    A split is accepted when the SSE reduction exceeds penalty_mult * log(n) * robust variance.
    Returns sorted indices where a new segment starts.
    """
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 * min_seg:
        return []
    mad = np.median(np.abs(y - np.median(y))) * 1.4826 or (y.std() or 1.0)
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
    """Label used everywhere in the report (rule written in README)."""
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
