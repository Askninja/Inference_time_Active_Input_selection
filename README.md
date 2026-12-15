# Active test acquisition for ICU phenotyping

Code for choosing which lab tests to request for an ICU patient, balancing 25-label phenotyping accuracy against test
cost. It trains a predictor that accepts any subset of test results, and evaluates a greedy information-gain chooser
against fixed ordering rules, on the first 48 h of MIMIC-IV ICU stays.

At the end of each 6 h window the chooser can request any of 7 tests: chemistry, CBC, differential, blood gas, liver,
coagulation and cardiac. Policies are scored at 24 h and 48 h with macro AUROC and AUPRC.

**This repository contains code only.** It has no patient data, trained models or results.

## Files

All code is in `predictor/`.

| File | What it does |
|---|---|
| `data_loader.py` | Loads the preprocessed dataset and groups it into time windows, with labels and validity flags. |
| `tokens.py` | Turns the dataset into model inputs, with one token per available test result. |
| `model.py` | The predictor network. A result the model does not have simply has no token. |
| `train_phenotype.py` | Trains the predictor with random hiding of test results, then scores it with no ordered results (floor) and with all of them (ceiling). |
| `guesser.py` | Trains a model that predicts what a test would return, using the frozen predictor. |
| `chooser.py` | The method: requests tests by expected information gain minus λ × cost. |
| `policy_eval.py` | Evaluates the baselines (512 fixed rules, random, copy-the-doctor) and plots cost against AUROC. |
| `static_order.py` | Baseline that uses one fixed test order for every patient. |
| `bootstrap_compare.py` | Paired bootstrap of the chooser against the best fixed rule at the same or lower cost. |
| `analyze_phenotype.py` | Analyses a trained predictor: effect of ED inputs, per-phenotype scores and the value of each test. |
| `lgbm_baseline.py` | LightGBM check of the floor and ceiling scores. |

## Requirements

Python 3 with `torch`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `lightgbm` and `matplotlib`.

The scripts also need the preprocessed hourly dataset, which is not in this repository. It is derived from MIMIC-IV, which
requires credentialed PhysioNet access.

## Running

Replace the paths in angle brackets. `<v3>` is the dataset directory and `<run>` is the model output directory.

```bash
# 1. Models
python predictor/train_phenotype.py --v3 <v3> --out <run> --hiding mixed
python predictor/guesser.py --v3 <v3> --run <run>

# 2. Baselines, method and comparison
python predictor/policy_eval.py --v3 <v3> --run <run>
python predictor/chooser.py --v3 <v3> --run <run> --eig bald --weight none --n_samples 16 \
    --lambdas 1e-05,2.31013e-05,5.3367e-05,0.000123285,0.000284804,0.000657933,0.00151991,0.00351119,0.00811131,0.0187382,0.0432876,0.1
python predictor/static_order.py --v3 <v3> --run <run>
python predictor/bootstrap_compare.py --v3 <v3> --run <run>
```

Scripts score the validation split by default. `--eval_test` scores the test split and is meant for the final
evaluation only.
