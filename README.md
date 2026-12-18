# mediation-stress-test

Stress tests for **high-dimensional mediation analysis**: exposure X → hundreds of candidate mediators M (e.g. methylation sites, metabolites, gene expression) → outcome Y.
The goal is to find which mediators carry the effect of X on Y. Common pipelines can report many more false discoveries than their nominal FDR suggests.

Everything is simulated, so the true mediators are known and each method's **false discovery rate (FDR)** and **power** can be measured exactly.

## What is tested

A mediator is real only if X affects it (α ≠ 0) **and** it affects Y given X (β ≠ 0). The hard part is the *composite null*: mediators with only α ≠ 0 or only β ≠ 0 are not mediators, but each half of the test can look significant.

| method | what it does |
|---|---|
| `marginal` | one mediator at a time: M_j ~ X + C, Y ~ X + C + M_j, p = max(p_α, p_β), BH |
| `same-data` | lasso screening of Y on (X, C, M), then joint OLS + BH on the **same** samples (double dipping) |
| `split` | screen on one half, test α and β on the other half, BH on the screened family |
| `cross-fit` | split in both directions, combine the two p-values with the Cauchy combination test |

Simulation (`medst/simulate.py`): standardised exposure, two observed confounders, block-correlated mediator noise (blocks of 10, correlation ρ), direct effect of X on Y.

## Results (target FDR q = 0.10, 30 replicates per cell)

| scenario | method | FDR | power |
|---|---|---|---|
| many exposure-only nulls (200 with α≠0, β=0) | marginal | 0.20 | 0.66 |
| | **same-data** | **0.32** | 1.00 |
| | split | 0.03 | 0.86 |
| | cross-fit | 0.02 | 0.95 |
| correlated mediators (ρ = 0.6) | **marginal** | **0.37** | 0.50 |
| | same-data | 0.07 | 0.99 |
| | split | 0.05 | 0.58 |
| | cross-fit | 0.04 | 0.71 |
| no true mediators (100 α-only, 100 β-only) | marginal | 0.27 | – |
| | **same-data** | **0.70** | – |
| | split | 0.03 | – |
| | cross-fit | 0.03 | – |

![FDR and power](results/fdr_power.png)

**What the results show**
1. Testing one mediator at a time ignores the other mediators, so correlated neighbours of a real mediator are reported too (FDR 0.37 at a nominal 0.10).
2. Selecting with the lasso and then testing on the same samples gives p-values that are far too small. With **no** real mediators, 70% of runs still report at least one.
3. Sample splitting restores FDR control; cross-fitting recovers most of the power that a single split loses.
4. FDR control costs power: in the correlated setting, split and cross-fit find 58–71% of the real mediators at n = 400.

## Limitations / next steps
- Linear models, Gaussian noise, continuous exposure and outcome. Binary outcomes, survival and exposure–mediator interaction are not covered.
- The max-p (joint significance) test is conservative under the composite null; the Dai–Stanford–LeBlanc mixture correction or DACT would add power.
- Unmeasured mediator–outcome confounding is not simulated; that breaks every method here and needs sensitivity analysis.

## Reproducing the results

```bash
pip install -e . pytest
pytest -q
python run_all.py
```

`run_all.py` runs every scenario and method (about 2 minutes on a CPU) and writes `results/results.json` and the figure.
