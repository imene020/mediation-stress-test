"""Simulated high-dimensional mediation with known truth.

X (exposure, standardised) -> M_1..M_p (mediators, block-correlated) -> Y.
Mediator j is a TRUE mediator only if alpha_j != 0 AND beta_j != 0.
Two kinds of null mediators make the problem hard (the "composite null"):
  * alpha != 0, beta = 0  (affected by X, no effect on Y)
  * alpha = 0, beta != 0  (affects Y, not affected by X)
plus the full null alpha = beta = 0.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class MedData:
    X: np.ndarray
    M: np.ndarray
    Y: np.ndarray
    C: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    @property
    def truth(self):
        return (self.alpha != 0) & (self.beta != 0)


def simulate(n=300, p=500, n_true=10, n_alpha_only=30, n_beta_only=30, effect=0.35,
             rho=0.3, block=10, direct=0.3, seed=0):
    rng = np.random.default_rng(seed)
    alpha, beta = np.zeros(p), np.zeros(p)
    idx = rng.permutation(p)
    t, a, b = idx[:n_true], idx[n_true:n_true + n_alpha_only], idx[n_true + n_alpha_only:n_true + n_alpha_only + n_beta_only]
    sgn = lambda k: rng.choice([-1, 1], k)
    alpha[t] = sgn(len(t)) * effect; beta[t] = sgn(len(t)) * effect
    alpha[a] = sgn(len(a)) * effect
    beta[b] = sgn(len(b)) * effect
    C = rng.normal(size=(n, 2))                                   # two observed confounders
    X = 0.4 * C[:, 0] + rng.normal(size=n)
    X = (X - X.mean()) / X.std()
    # block-correlated mediator noise
    E = rng.normal(size=(n, p))
    shared = rng.normal(size=(n, p // block))
    E = np.sqrt(1 - rho) * E + np.sqrt(rho) * np.repeat(shared, block, axis=1)
    M = X[:, None] * alpha + 0.3 * C[:, [1]] + E
    Y = direct * X + M @ beta + 0.3 * C[:, 0] + rng.normal(size=n)
    return MedData(X, M, Y, C, alpha, beta)
