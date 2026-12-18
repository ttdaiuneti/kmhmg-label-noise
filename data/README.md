# Data

The twelve benchmark tables, as used in the experiments.

`uci/` holds nine files in the format distributed with the published MHMG-RS code
(<https://github.com/ttdaiuneti/MHMG-RS>): no header, attributes first, class label last.

| File | Data set | Source |
|---|---|---|
| `uci/1.csv` | Wine | UCI |
| `uci/2.csv` | WDBC | UCI |
| `uci/3.csv` | Ionosphere | UCI |
| `uci/4.csv` | Dermatology | UCI |
| `uci/5.csv` | Sonar | UCI |
| `uci/6.csv` | Urban land cover | UCI |
| `uci/7.csv` | Musk (version 1) | UCI |
| `uci/8.csv` | Arrhythmia | UCI |
| `uci/10.csv` | Parkinsons | UCI |

`extra/` holds three files with a header row and a `label` column; attributes are min-max scaled over the whole table
(the experiments scale again on each training fold, which undoes this affine step).

| File | Data set | Source |
|---|---|---|
| `extra/heart-statlog.csv` | Statlog (Heart) | OpenML data_id 53 (copy of the UCI data set) |
| `extra/med-wpbc.csv` | Breast Cancer Wisconsin (Prognostic) | UCI id 16; 4 objects with missing values removed (198 to 194) |
| `extra/diabetes.csv` | Pima Indians Diabetes | OpenML data_id 37 |

Preparation applied by the loader (`src/datasets.py`, `src/run_static_12.py`, `src/heart_onehot.py`):

- Arrhythmia: missing values (one in this copy) are replaced by the attribute median; classes with fewer than five
  objects are removed so that every class appears in each fold (452 to 443 objects). Its nominal attributes are binary.
- Dermatology: one object with an invalid label is removed (366 to 365).
- Heart: the three multi-valued nominal attributes (chest pain type, resting electrocardiographic result, thal) are
  one-hot encoded, which gives 20 attributes.

Please cite the original data sets (UCI Machine Learning Repository, <https://archive.ics.uci.edu>) when using them.
