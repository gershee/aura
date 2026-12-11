"""Lightweight numpy/scipy statistical utilities (OLS with HC3 SEs, Ridge, ROC-AUC)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ols_hc3(X: np.ndarray, y: np.ndarray, col_names: list[str] | None = None) -> dict:
    """OLS with HC3 heteroskedasticity-robust standard errors. Adds intercept automatically."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n = len(y)
    Xd = np.column_stack([np.ones(n), X]) if X.shape[1] > 0 else np.ones((n, 1))
    names = ["Intercept"] + (col_names if col_names is not None else [f"x{i}" for i in range(X.shape[1])])
    beta, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ beta
    resid = y - yhat
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    H_diag = np.einsum("ij,jk,ik->i", Xd, XtX_inv, Xd)
    denom = np.clip(1.0 - H_diag, 1e-6, None)
    w = (resid / denom) ** 2
    meat = (Xd * w[:, None]).T @ Xd
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tval = beta / se
    df_res = max(n - Xd.shape[1], 1)
    pval = 2.0 * stats.t.sf(np.abs(tval), df_res)
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "params": dict(zip(names, beta)),
        "se": dict(zip(names, se)),
        "t": dict(zip(names, tval)),
        "p": dict(zip(names, pval)),
        "r2": float(r2),
        "resid": resid,
        "yhat": yhat,
        "n": n,
    }


def add_dummies(df: pd.DataFrame, col: str, prefix: str) -> tuple[np.ndarray, list[str]]:
    if col not in df.columns:
        return np.empty((len(df), 0)), []
    cats = sorted(df[col].dropna().unique())
    if len(cats) <= 1:
        return np.empty((len(df), 0)), []
    arrs = [(df[col] == c).astype(float).values for c in cats[1:]]
    names = [f"{prefix}_{c}" for c in cats[1:]]
    return np.column_stack(arrs), names


def ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 50.0):
    X_tr = np.asarray(X_tr, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    y_tr = np.asarray(y_tr, dtype=float)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    y_mu = y_tr.mean()
    yc = y_tr - y_mu
    p = Z_tr.shape[1]
    w = np.linalg.solve(Z_tr.T @ Z_tr + alpha * np.eye(p), Z_tr.T @ yc)
    pred = y_mu + Z_te @ w
    return pred, w


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def mae_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
