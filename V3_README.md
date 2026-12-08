# SkyGuard AI — V3 experimental optimization

This package contains the two replacement ML files, a trained model from the supplied Kolkata reanalysis dataset, and actual evaluation reports. It is an experimental precision improvement, not a solved high-recall detector. No other application files or existing database are replaced. The selected candidate maximized F1 on the original 2024 benchmark; two additional multi-scenario calibration experiments did not improve that validation F1. The alternative results are documented in experiment_comparison.csv; their code is not part of this package. 2025 was repeatedly inspected during development, so its results are retrospective and a new untouched period is required for a final generalization claim.

## Actual measured metrics (2024 + 2025)
V2: precision 14.71%, recall 16.53%, F1 15.56%, TP 60, FP 348, FN 303, events 14/17.
V3: precision 28.04%, recall 16.53%, F1 20.80%, TP 60, FP 154, FN 303, events 15/17. Heatwave: 0 false alarms / 168 labelled validation hours.
2025 recall declined from 19.89% to 8.29%. Frozen root-cause recall remains zero; two frozen readings were alerted as drift. Generic and frozen alert modes were disabled by validation selection. The SHAP chart explains the original statistical ensemble, not the learned drift classifier. The new supervised component is trained on randomized artificial faults on clean historical 2023 weather; the benchmark likewise uses injected faults, not measured physical sensor failures. Zero heatwave FPR is not guaranteed on new weather events.

## Run (PowerShell, from existing project folder)
Extract this archive into the existing project. Back up ml/detector.py and ml/train.py first. New model is stored under a separate filename; your original model is not overwritten.

```powershell
$env:SKYGUARD_MODEL_PATH = "ml/models/skyguard_model_v3.pkl"
$env:SKYGUARD_DEMO_CSV = "data/kolkata_aws_injected.csv"
$env:SKYGUARD_DB_PATH = "data/historical_v3.db"
python run_demo.py backend
```
In a second activated terminal: `python run_demo.py dashboard`.

Optional retraining (same original dataset):

```powershell
python -m ml.train --clean data/kolkata_aws.csv --injected data/kolkata_aws_injected.csv --truth data/ground_truth.csv --model ml/models/skyguard_model_v3.pkl --report-dir ml/reports/v3 --require-zero-heatwave-fpr
```

No new packages required. Model produced using Python 3.13.5, scikit-learn 1.8.0 and CPU torch 2.10.0; source parsed with Python 3.11 grammar, Windows runtime not tested. If model loading fails with mismatched library versions, retrain locally with existing pinned dependencies. Load only trusted joblib model files. Reloaded model reproduced all 26,304 batch decisions; 39 sampled 169-hour causal replays matched. One streaming drift update with first-use SHAP returned valid JSON; cold latency was about 8.55 seconds, so a real-time latency target is not established. Legacy model loading and FastAPI health, ingestion and readings tested on temporary DB. No original database changed.
