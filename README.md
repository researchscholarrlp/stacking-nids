# Does Stacking Help Network Intrusion Detection? A Leakage-Aware Evaluation on UNSW-NB15 and NSL-KDD

Code for Paper 1 of the PhD work of Rakshitha L P (Department of Mathematics, NMIT, Nitte (Deemed to be University)).
Guide and corresponding author: Dr. Kiran S.

## What the paper tests
Whether stacking Random Forest and XGBoost (logistic-regression meta-learner) beats a single tuned XGBoost on UNSW-NB15 and NSL-KDD, under grouped 10-fold cross-validation (identical feature rows stay in one fold), preprocessing fitted on training folds only, and an official test set scored once.

## Data (not included)
- UNSW-NB15: official training and testing partitions (UNSW Canberra): https://research.unsw.edu.au/projects/unsw-nb15-dataset
- NSL-KDD: `KDDTrain+.txt` and `KDDTest_Labelled.txt` (22,544 test rows with attack names; R2L 2,752, U2R 200). The binary-label `KDDTest+.txt` cannot be used. Source: https://www.unb.ca/cic/datasets/nsl.html
- Put the files in the Google Drive folder `phd_data/`. The notebooks and scripts read and write that folder.

## Contents
Run in this order in Colab.

| File | What it does |
| --- | --- |
| `notebooks/` | Earlier notebooks: grouped folds, first base models, first stacks (untuned round; its numbers are not the paper's) |
| `04_unsw_tuning_and_tuned_base_models.ipynb` | UNSW-NB15: Random Forest and XGBoost settings screen on folds 0-2, tuned out-of-fold and test probabilities. Random Forest leaf size 3 chosen (leaf 5: 0.6327 against 0.6387) |
| `05_unsw_tuned_stacks_and_nsl_kdd_final.ipynb` | UNSW-NB15 tuned stacks, grouped bootstrap, McNemar with Holm, Normal-weight sweep, per-class table; NSL-KDD tuning screen, base models, stacks, weight selection |
| `04_nsl_tuning_screen.py` | NSL-KDD settings screen on folds 0-2 (first line prints 0.9353) |
| `05_nsl_oof_and_test.py` | NSL-KDD tuned base models, out-of-fold and official test (OOF 0.9542 and 0.9537; test 0.5416 and 0.4953) |
| `06_nsl_stacks_bootstrap_mcnemar_sweep.py` | NSL-KDD stacks, bootstrap, McNemar, weight sweep (stack test 0.5203) |
| `07_nsl_weight_selection.py` | NSL-KDD Normal weight chosen on out-of-fold rows, test scored once (XGBoost w = 0.3, test 0.5558) |
| `scripts/` | Earlier helper scripts, including the figures script |
| `results/` | Small result tables (CSV) behind the paper's tables |

## Settings
Fold ids are saved and reused for every model. UNSW-NB15: XGBoost depth 16, 300 trees, learning rate 0.1, square-root-balanced sample weights. Random Forest 300 trees, max_features 0.5, minimum leaf size 3, balanced-subsample class weights. NSL-KDD: XGBoost depth 8 with balanced sample weights; same Random Forest setting. Settings were chosen on training folds 0-2 only. Base-model seeds 0, 1, 2 for the Random Forest test fits; XGBoost has no row or column sampling, so its seed does not matter. GPU and CPU XGBoost differ by about 0.001 macro-F1. A 1D CNN was trained in the first round, trained poorly (0.437 CV macro-F1) and is not used in the paper.

## Notes
The Normal-weight sweep on the UNSW-NB15 test set is a diagnostic. The weight was not chosen on that test set. On NSL-KDD the weight is chosen on out-of-fold rows and the test set is scored once. McNemar p-values are anti-conservative because of duplicate rows.
