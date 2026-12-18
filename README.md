# Attribute reduction under label noise with k-th nearest-enemy granules: code, data and results

Code, data and fold-level results for the manuscript

> T.D. Tran, T.H.L. Luong, *Attribute Reduction under Label Noise with k-th Nearest-Enemy Granules*.

The model extends the maximal homogeneous metric granules of MHMG-RS:

> N.T.T. Tram, N.L. Giang, N.M. Hung, T.D. Tran, *Attribute Reduction via Knowledge Energy and Maximal Homogeneous
> Metric Granules in Neighborhood Rough Sets*, International Journal of Approximate Reasoning 198 (2026) 109787.
> doi:[10.1016/j.ijar.2026.109787](https://doi.org/10.1016/j.ijar.2026.109787)

## Layout

```
src/            reducers and shared helpers
  kmhmg.py        k-MHMG: k-th enemy radius, homogeneous core, k-energy, Algorithm 1 (forward + minimality pass)
  kmhmg_safe.py   checked entry point for Algorithm 1 (see "Precondition" below)
  wknrs.py        WKNRS (weighted k-nearest-neighbour rough sets)
  shu2020.py      GEFS (neighbourhood entropy, static version)
  xinyang2022.py  NIAR (neighbourhood probabilistic rough sets, static version)
  aknrs.py        S-AKNRS (our implementation; no code was released with the original paper)
  datasets.py, run_static_12.py, heart_onehot.py   data loading and preparation
experiments/    runners, raw fold-level results (CSV) and analysis outputs
theory/         checks of Theorem 1 on the benchmark data and the worked example
paper/          scripts that write every number, table and figure of the manuscript
data/           the twelve data sets as used (see data/README.md)
PATH_EDITS.md   every difference between these files and the code that produced the results
```

## Requirements

Python 3.13 with the packages in `requirements.txt` (versions used for the reported results):

```
pip install -r requirements.txt
```

## Results shipped with the repository

Each row is one outer fold (12 data sets x 3 seeds x 5 folds), with clean labels (`noise_eta = 0`) or with 20% of the
training labels flipped (`noise_eta = 0.2`). Test labels are never changed. Selected attributes are stored as
zero-based column indices (`reduct`).

| File | Content |
|---|---|
| `experiments/final_kmhmg.csv` | k-MHMG at the chosen order and at k = 1: accuracy (3-NN, SVM-RBF), reduct, time, gamma_k(C) profile |
| `experiments/nested_tuned.csv` | GEFS, WKNRS, NIAR with fully nested tuning: chosen grid point, inner score, reduct, time |
| `experiments/aknrs_final.csv` | S-AKNRS |
| `experiments/final_all_methods_folds.csv` | the five methods in one table (input of the statistics) |
| `experiments/noise_sweep.csv` | k-MHMG at every order k in {1,2,3,5,7,10}, noise rates 0 to 0.4, with controls (all attributes, random subsets, majority class) |
| `experiments/coverage_on_reducts.csv` | share of protected objects on the selected reducts |
| `theory/flip_bracket_check.csv` | both inequalities of Theorem 1 on every unflipped object, and the share with a_i < k |

## Reproducing the results

Regenerate every number, table and figure of the manuscript from the shipped CSVs:

```
cd paper
python ../theory/example_table.py # worked example of Section 2
python make_results_tex.py        # paper/generated/numbers.tex and tables
python make_figures.py            # paper/figures/*.pdf
python ../experiments/extra_review_checks.py
```

Re-run the experiments (from `experiments/`; each runner is resumable and writes one file per fold):

```
python run_final.py                    # k-MHMG
python ../src/run_static_aknrs.py      # S-AKNRS
python run_review_fixes.py nested      # GEFS, WKNRS, NIAR, fully nested tuning (the longest run: about 7 h on 9 cores)
python run_noise_sweep.py              # all orders, noise rates 0-0.4
python ../theory/check_flip_bracket.py
python check_min_enemies.py; python time_halfgain.py; python count_minimality.py; python coverage_on_reducts.py
python analyze_final.py > final_analysis.txt; python analyze_noise_sweep.py > noise_sweep_analysis.txt
```

Folds come from `StratifiedKFold(5, shuffle=True)` with seeds 42, 7 and 123. Label noise is drawn by `inject` in
`src/run_static_kcv.py`: for each fold, 20% of the training objects (rounded) are drawn without replacement and given a
label chosen uniformly among the other classes. The 3-NN classifier breaks distance ties in an order that can depend on
the number of BLAS threads; we found one fold (Dermatology) where this changes one test prediction.

## Precondition of the k-MHMG implementation

`kmhmg.make_kmhmg_reduct_fn` starts the forward pass from gamma = 0, while Algorithm 1 starts from gamma_k(empty set).
The two agree when every object has at least k enemies, which held in all reported runs (at least 36 enemies, k <= 10).
For other data, use `kmhmg_safe.kmhmg_reduct(X, y, k)`, which checks this condition, and run with `backward=True`
(the minimality pass), as in the experiments.

## License

MIT (see `LICENSE`). The data sets keep the terms of their original sources.
