# Differences from the code that produced the results

Reducers in `src/` (kmhmg, wknrs, shu2020, xinyang2022, aknrs) are byte-identical copies. The other files differ only as listed:

- `src/datasets.py` (from `datasets.py`, sha256 1e21f92c3f2d): data path
- `src/run_static_kcv.py`: only `inject` and `evaluate` of the original module (verbatim); data path relative.
- `src/run_static_tuned.py`: only `GRIDS`, `FACT`, `inject` of the original module (verbatim).
- `src/run_static_12.py`: `_patch` verbatim; `load_extra` reads `data/extra/<name>.csv` and returns Heart one-hot (in the runs this was done by `heart_onehot.install()`, which is kept and is now a no-op wrapper).
- `src/rerun_backward.py`: only `check_SN` (verbatim).
- `src/heart_onehot.py` (from `heart_onehot.py`, sha256 a0a54cecd97b): data path
- `src/run_static_aknrs.py` (from `run_static_aknrs.py`, sha256 a745b0ad6c64): output paths
- `experiments/run_final.py` (from `run_final.py`, sha256 980d5193a490): path to src/
- `experiments/run_noise_sweep.py` (from `run_noise_sweep.py`, sha256 96ba62bba12d): path to src/
- `experiments/run_review_fixes.py` (from `run_review_fixes.py`, sha256 73e1872c2a05): path to src/
- `experiments/coverage_on_reducts.py` (from `coverage_on_reducts.py`, sha256 45048d181107): path to src/
- `experiments/check_min_enemies.py` (from `check_min_enemies.py`, sha256 bd66ca85ffc6): path to src/
- `experiments/time_halfgain.py` (from `time_halfgain.py`, sha256 44f9a2991333): path to src/
- `experiments/count_minimality.py` (from `count_minimality.py`, sha256 e9d557b3b6fe): path to src/
- `experiments/analyze_noise_sweep.py` (from `analyze_noise_sweep.py`, sha256 7ed0739d4c3c): unchanged
- `experiments/extra_review_checks.py` (from `extra_review_checks.py`, sha256 844eb1ed004b): path to src/
- `experiments/analyze_final.py` (from `_analyze_final_inputs_replaced.py`, sha256 eff821096784): analysis of the results: its two input lines point to nested_tuned.csv and aknrs_final.csv; docstring and unused path
- `theory/check_flip_bracket.py` (from `check_flip_bracket.py`, sha256 9b97b8128ee4): path to src/
- `paper/make_results_tex.py` (from `make_results_tex.py`, sha256 e35fd4bfac44): paths to src/ and experiments/
