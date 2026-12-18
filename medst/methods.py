"""Mediator selection procedures, all returning p-values for every mediator.

The key distinction is whether the same data are used to SELECT candidate mediators
and to TEST them ("double dipping"), which invalidates the p-values.
"""
import numpy as np
from scipy import stats


def bh(p, q=0.05):
    """Benjamini-Hochberg. NaN entries (mediators not carried forward by screening) are never selected
    and do not count in m, i.e. BH is applied to the screened family only."""
    p = np.asarray(p, float); full = np.zeros(len(p), bool); ok = ~np.isnan(p)
    if ok.sum() == 0:
        return full
    full[ok] = _bh(p[ok], q)
    return full


def _bh(p, q):
    m = len(p); o = np.argsort(p)
    thr = q * np.arange(1, m + 1) / m
    passed = np.nonzero(p[o] <= thr)[0]
    sel = np.zeros(m, bool)
    if len(passed):
        sel[o[:passed.max() + 1]] = True
    return sel


def _ols_t(Z, y, col):
    """t-test p-value for coefficient `col` in OLS of y on Z (Z includes intercept)."""
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    r = y - Z @ coef
    dof = Z.shape[0] - Z.shape[1]
    s2 = r @ r / dof
    cov = s2 * np.linalg.pinv(Z.T @ Z)
    t = coef[col] / np.sqrt(cov[col, col])
    return coef[col], 2 * stats.t.sf(abs(t), dof)


def alpha_pvals(d, rows):
    """M_j ~ X + C for every mediator (vectorised OLS)."""
    Z = np.column_stack([np.ones(len(rows)), d.X[rows], d.C[rows]])
    coef, *_ = np.linalg.lstsq(Z, d.M[rows], rcond=None)
    r = d.M[rows] - Z @ coef
    dof = len(rows) - Z.shape[1]
    s2 = (r ** 2).sum(0) / dof
    v = np.linalg.pinv(Z.T @ Z)[1, 1]
    t = coef[1] / np.sqrt(s2 * v)
    return coef[1], 2 * stats.t.sf(np.abs(t), dof)


def screen(d, rows, k):
    """Outcome-model screening: cross-validated lasso of Y on (X, C, M); keep the non-zero mediators,
    capped at the k largest |coefficients| so the follow-up OLS keeps enough degrees of freedom."""
    from sklearn.linear_model import LassoCV
    Zl = np.column_stack([d.X[rows], d.C[rows], d.M[rows]])
    l = LassoCV(cv=5, alphas=30, max_iter=5000, random_state=0).fit(Zl, d.Y[rows])
    c = np.abs(l.coef_[3:]); nz = np.nonzero(c)[0]
    if len(nz) > k:
        nz = nz[np.argsort(-c[nz])[:k]]
    return np.sort(nz)


def screen_sis(d, rows, k):
    """Sure independence screening: top-k mediators by |corr(M_j, Y)| after removing X, C."""
    Z = np.column_stack([np.ones(len(rows)), d.X[rows], d.C[rows]])
    ry = d.Y[rows] - Z @ np.linalg.lstsq(Z, d.Y[rows], rcond=None)[0]
    rm = d.M[rows] - Z @ np.linalg.lstsq(Z, d.M[rows], rcond=None)[0]
    cor = np.abs((rm * ry[:, None]).sum(0) / (np.linalg.norm(rm, axis=0) * np.linalg.norm(ry) + 1e-12))
    return np.argsort(-cor)[:k]


def beta_pvals(d, rows, sel):
    """Y ~ X + C + M_sel jointly (OLS on the screened set)."""
    Z = np.column_stack([np.ones(len(rows)), d.X[rows], d.C[rows], d.M[rows][:, sel]])
    coef, *_ = np.linalg.lstsq(Z, d.Y[rows], rcond=None)
    r = d.Y[rows] - Z @ coef
    dof = len(rows) - Z.shape[1]
    cov = (r @ r / dof) * np.linalg.pinv(Z.T @ Z)
    k0 = 4
    t = coef[k0:] / np.sqrt(np.diag(cov)[k0:])
    return coef[k0:], 2 * stats.t.sf(np.abs(t), dof)


def joint_significance(d, select_rows, test_rows, k):
    """Screen on select_rows, test a_j and b_j on test_rows; p_j = max(p_alpha, p_beta)."""
    p = np.full(d.M.shape[1], np.nan)
    sel = screen(d, select_rows, k)
    _, pa = alpha_pvals(d, test_rows)
    _, pb = beta_pvals(d, test_rows, sel)
    p[sel] = np.maximum(pa[sel], pb)
    return p


def sobel(d, select_rows, test_rows, k):
    """Classic Sobel test of alpha*beta on the screened set (known to be conservative
    under the full null but miscalibrated with screening on the same data)."""
    p = np.ones(d.M.shape[1])
    sel = screen(d, select_rows, k)
    a, _ = alpha_pvals(d, test_rows)
    # standard errors
    rows = test_rows
    Z = np.column_stack([np.ones(len(rows)), d.X[rows], d.C[rows]])
    r = d.M[rows] - Z @ np.linalg.lstsq(Z, d.M[rows], rcond=None)[0]
    se_a = np.sqrt((r ** 2).sum(0) / (len(rows) - Z.shape[1]) * np.linalg.pinv(Z.T @ Z)[1, 1])
    b, pb = beta_pvals(d, rows, sel)
    se_b = np.abs(b) / np.maximum(stats.norm.isf(pb / 2), 1e-12)
    z = a[sel] * b / np.sqrt(b ** 2 * se_a[sel] ** 2 + a[sel] ** 2 * se_b ** 2 + 1e-12)
    p[sel] = 2 * stats.norm.sf(np.abs(z))
    return p


def run(d, method, k=None, seed=0):
    n = len(d.Y); k = k or int(0.4 * n)
    allr = np.arange(n)
    if method == "marginal":
        return marginal(d)
    if method == "same-data":
        return joint_significance(d, allr, allr, k)
    if method == "sobel same-data":
        return sobel(d, allr, allr, k)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n); h1, h2 = perm[: n // 2], perm[n // 2:]
    k2 = int(0.4 * len(h2))
    if method == "split":
        return joint_significance(d, h1, h2, k2)
    if method == "cross-fit":   # both directions, combined with the Cauchy combination test
        p1 = joint_significance(d, h1, h2, k2); p2 = joint_significance(d, h2, h1, k2)
        # a mediator screened in only one direction keeps that p-value; screened in both -> Cauchy combination
        q1, q2 = np.where(np.isnan(p1), p2, p1), np.where(np.isnan(p2), p1, p2)
        T = 0.5 * np.tan((0.5 - q1) * np.pi) + 0.5 * np.tan((0.5 - q2) * np.pi)
        return np.clip(0.5 - np.arctan(T) / np.pi, 0, 1)
    raise ValueError(method)


def marginal(d, rows=None):
    """Naive one-mediator-at-a-time analysis: M_j ~ X + C and Y ~ X + C + M_j.
    Ignores the other mediators, so correlated neighbours of a true mediator look like mediators."""
    rows = np.arange(len(d.Y)) if rows is None else rows
    _, pa = alpha_pvals(d, rows)
    Z0 = np.column_stack([np.ones(len(rows)), d.X[rows], d.C[rows]])
    y = d.Y[rows]
    pb = np.empty(d.M.shape[1])
    for j in range(d.M.shape[1]):
        _, pb[j] = _ols_t(np.column_stack([Z0, d.M[rows, j]]), y, Z0.shape[1])
    return np.maximum(pa, pb)
