import numpy as np
from medst.simulate import simulate
from medst.methods import bh, run, alpha_pvals


def test_truth_definition():
    d = simulate(seed=0)
    assert d.truth.sum() == 10
    assert ((d.alpha != 0) & (d.beta == 0)).sum() == 30


def test_bh_ignores_nan_and_controls_uniform():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    assert bh(p, 0.1).sum() <= 5
    p2 = np.array([np.nan, 1e-6, 0.5])
    assert bh(p2, 0.05).tolist() == [False, True, False]


def test_alpha_pvals_uniform_under_null():
    d = simulate(seed=1, n_true=0, n_alpha_only=0, n_beta_only=0)
    _, pa = alpha_pvals(d, np.arange(len(d.Y)))
    assert 0.03 < (pa < 0.05).mean() < 0.08


def test_split_controls_fdr_where_same_data_fails():
    kw = dict(n=300, n_alpha_only=200, n_beta_only=10, rho=0.3, effect=0.5)
    f = {"same-data": [], "split": []}
    for s in range(6):
        d = simulate(seed=50 + s, **kw)
        for m in f:
            sel = bh(run(d, m, seed=s), 0.1)
            f[m].append((sel & ~d.truth).sum() / max(sel.sum(), 1))
    assert np.mean(f["same-data"]) > 0.15
    assert np.mean(f["split"]) < 0.12


def test_marginal_inflates_with_correlation():
    d = simulate(seed=3, n=400, rho=0.6, effect=0.5)
    sel = bh(run(d, "marginal"), 0.1)
    assert (sel & ~d.truth).sum() / max(sel.sum(), 1) > 0.15
