# SkyGuard AI

**Physics-informed, explainable anomaly detection for automatic weather stations.**

`Python 3.11` · `PyTorch` · `Scikit-learn` · `STL` · `SHAP` · `FastAPI` · `Streamlit` · `Plotly` · `SQLite`

SkyGuard AI is a personal portfolio project that monitors temperature (°C), surface pressure (hPa), and relative humidity (%) in real time. It detects suspected sensor failures while preserving plausible extreme weather. The bundled offline demo uses synthetic weather and actual model inference; historical-data download and training are supported separately.

## Problem

A weather sensor can report an unusually high temperature due to a real heatwave or a hardware fault. A purely statistical outlier detector may confuse these cases. Frozen values, calibration drift, invalid readings and communication silence can also compromise weather data. The system needs to detect faults, explain decisions, preserve raw measurements and avoid unnecessary alerts.

## Solution

SkyGuard AI combines three statistical/ML techniques with psychrometric checks and a Genuine Event Guard. It uses exactly three measured weather parameters; calendar information, residuals and dew point are derived features, not additional sensors.

```text
Temperature | Surface pressure | Relative humidity
                       |
                FastAPI ingestion
                       |
         STL daily + calendar baseline
                       |
         7 features: T, P, RH, hour,
                  3 residuals
                       |
      +----------------+----------------+
      |                |                |
 Isolation Forest   Autoencoder     STL residual
      35%            35%               20%
      +----------------+----------------+
                       |       Physics checks (10%)
                       +---------------+
                       v               |
            Weighted score (0–100) <---+
                       |
            Fault signatures + Genuine Event Guard
                       |
       +---------------+-----------------+
       |               |                 |
     Normal      Suspected fault    Valid extreme
                     / review        weather event
       |               |                 |
       |       SHAP + imputation         |
       +---------------+-----------------+
                       |
           Recovery-aware deduplication
                       |
              SQLite + bounded cache <--- Communication watchdog
                       |
                 Streamlit / Plotly
```

- **Isolation Forest:** identifies unusual multivariate observations.
- **Autoencoder:** CPU-friendly `7 → 16 → 8 → 16 → 7` network trained on clean data; reconstruction error measures novelty.
- **STL:** learns daily cycles and a calendar baseline from clean training data; inference does not use future observations.
- **Physics:** checks rates of change, dew-point plausibility and coordinated temperature, humidity and pressure behavior. These are evidence, not universally conclusive physical laws.
- **Genuine Event Guard:** preserves plausible sustained extreme weather without overriding independent strong sensor-fault evidence. Uncertain observations can be sent for review.
- **Explainability:** exact SHAP on the statistical ensemble, separate rule-based explanations for missing/invalid readings, and top-two feature attributions.
- **Reliability:** spike-recovery deduplication, autonomous dropout detection after three expected arrival intervals, and restart recovery from SQLite. Imputed values never overwrite raw data.

## Quick start — 3 commands

Prerequisites: Python 3.11, an activated virtual environment, and an extracted/cloned repository. On Windows, create and activate an environment with `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` if needed. On Unix use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

Run from the repository root, using the same environment in both terminals:

```bash
python -m pip install -r requirements.txt
$env:SKYGUARD_MODEL_PATH = "ml/models/skyguard_model_v3.pkl"
$env:SKYGUARD_DEMO_CSV = "data/kolkata_aws_injected.csv"
python run_demo.py backend
```

Leave the backend running. In a second terminal:

```bash
python run_demo.py dashboard
```

Open **http://localhost:8501** for the dashboard and **http://127.0.0.1:8000/docs** for the API. The launcher selects the bundled synthetic model and replay CSV, with a separate `data/demo.db` database by default. Startup includes SHAP warm-up. No network data download or retraining is necessary for the demo. To use the CPU-only PyTorch wheel, install `torch==2.10.0` from `https://download.pytorch.org/whl/cpu` before the dependency installation. Only load trusted serialized model files.

## 60-second demo script

Start both servers and open the dashboard before the timer begins. Use **Demo replay → Demo Controls**. Each displayed reading represents one hour of historical/synthetic event time, replayed approximately every two seconds.

| Time | Action | What to show |
|---|---|---|
| 0–7 s | Open Live Monitor | Three weather traces, current readings and inference latency. |
| 7–20 s | Open Demo Controls; click Inject Spike | Red fault marker, SHAP explanation and estimated correction. Recovery should not create a duplicate spike alert. |
| 20–35 s | Click Inject Frozen Sensor | Repeated measurements and a frozen-sensor alert after the required observation window. |
| 35–54 s | Click Play Heatwave | Green `Genuine Event - Passed` markers; no fault alerts in the tested synthetic window. |
| 54–60 s | Point out accepted weather and latency | Explain why statistical novelty alone is insufficient. |

The 60-second script samples the heatwave replay, rather than waiting for all 36 readings (~72 seconds at the configured cadence). Actual UI timing depends on machine speed and network latency. Each scenario opens an isolated replay station; inspect Alerts or Station Health before switching if you want to examine that scenario in detail. Reset starts a fresh baseline without deleting stored history.

## Results

## ML Detector Evaluation — Historical Kolkata Weather

26,304 hourly historical weather observations (2023–2025)
obtained from Open-Meteo historical reanalysis, with 17
artificially injected fault events across five categories.

2023 data was used for training, 2024 for validation and
threshold optimization, and 2025 for subsequent evaluation.

### Performance Comparison

| Metric | Original V1 | Tuned V2 | Optimized V3 |
|---|---:|---:|---:|
| Precision | 6.44% | 14.71% | **28.04%** |
| Recall | 6.34% | 16.53% | 16.53% |
| F1-score | 6.39% | 15.56% | **20.80%** |
| True positives | 23 | 60 | 60 |
| False positives | 334 | 348 | **154** |
| False negatives | 340 | 303 | 303 |
| False alarm rate | 1.94% | 2.03% | **0.90%** |
| Fault event recall | 14/17 | 14/17 | **15/17** |
| Heatwave false-positive rate | 0/168 (0%) | 0/168 (0%) | **0/168 (0%)** |

### Optimization Highlights

- Reduced false alarms by 55.75% compared to V2.
- Improved precision by approximately 4.35x compared to V1.
- Detected 88.24% of injected fault events.
- Preserved zero false positives across the labelled
  historical heatwave period.
- Introduced Gradient Boosting-based conditional temperature
  modelling and supervised temporal fault classification.
- Added multi-window residual analysis and sensor-resolution-aware
  feature engineering.

### Evaluation Limitations

- Sensor faults are artificially injected into historical
  reanalysis data, not collected from faulty physical sensors.
- Event recall measures whether at least one alert was raised
  during an event, not whether every faulty reading was detected.
- Reading-level recall remains limited, particularly for slow drift.
- V3 recall on the 2025 evaluation period declined relative to V2.
- The selected V3 policy disables standalone statistical and
  frozen-sensor alert paths.
- Zero heatwave false positives apply only to the evaluated
  168-hour historical heatwave period.
- Independent evaluation on unseen weather data is required.

Detailed evaluation reports: [`ml/reports/v3/`](ml/reports/v3/)

### Backend reliability and latency — local sequential integration benchmark

| Metric | Measured result |
|---|---:|
| API round-trip mean (with SQLite commits) | 26.893 ms |
| 95th percentile | 39.703 ms |
| Maximum | 45.161 ms |
| Requests below 100 ms | 183/183 |
| Alert cache restored | 50/50 |
| Health samples restored | 168/168 |
| Spike + recovery | 1 alert |
| Autonomous dropout watchdog | Passed |

See [reliability report](backend/reliability_results.json) and [dashboard integration results](dashboard/test_results.json). The 36-reading synthetic dashboard heatwave replay produced 29 genuine-event classifications and zero sensor-fault alerts. The latency target was met in local sequential tests, not guaranteed under concurrency, network delay or different hardware.

## Dashboard screenshot guide

The three descriptions below are a capture checklist, not rendered screenshots. Capture them from the running app before publishing the repository; do not substitute mockups for working application screenshots.

| Suggested screenshot | Capture and caption |
|---|---|
| `docs/screenshots/01-live-monitor.png` | Live Monitor during a spike: three Plotly charts, red spike marker and correction diamond. Caption: “Real-time weather monitoring with model-generated anomaly markers.” |
| `docs/screenshots/02-alert-explanation.png` | Alerts after the spike: select the alert to show top SHAP contributors, original and corrected values, severity and confidence. Caption: “Explainable fault diagnosis and suggested imputation.” |
| `docs/screenshots/03-genuine-weather.png` | Demo Controls during heatwave replay: green accepted-event markers and zero fault alerts for that scenario. Caption: “Physics-informed extreme-weather verification on a synthetic replay.” |

Station Health is an additional useful screenshot: show the health gauge, residual history and maintenance recommendation. Missing calibration data is shown as unknown. See [screenshot checklist](docs/SCREENSHOTS.md).

## Repository structure

```text
SkyGuard-AI/
├── backend/                 # FastAPI, SQLite, demo replay, reliability tests
│   ├── main.py
│   ├── database.py
│   ├── demo.py
│   ├── test_backend.py
│   └── test_reliability.py
├── ml/                      # Detection, SHAP, training and tests
│   ├── detector.py
│   ├── explain.py
│   ├── train.py
│   ├── smoke_test.py
│   ├── test_explain.py
│   └── models/              # Historical trained model generated locally
├── dashboard/               # Streamlit and Plotly
│   ├── app.py
│   ├── charts.py
│   └── test_dashboard.py
├── data/                    # Historical download, injection and generated DB
│   ├── download_data.py
│   └── inject_anomalies.py
├── demo_fixture/            # Synthetic CSVs, event labels and trained model
├── benchmarks/              # ML-layer evaluation evidence
├── examples/                # Explanation outputs and earlier test evidence
├── docs/                    # Reliability notes, screenshot checklist
├── .streamlit/config.toml
├── .gitignore
├── requirements.txt
├── run_demo.py
├── PORTFOLIO.md
└── README.md
```

## API overview

| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | Process and persist a reading |
| GET | `/stream-demo` | SSE replay of weather readings |
| GET | `/alerts` | Latest 50 globally cached alerts; optional station filter |
| GET | `/stations/{id}/health` | Sensor health, drift and maintenance outlook |
| GET | `/stations/{id}/readings` | Recent processed readings |
| GET | `/stations` | Discover live stations |
| POST | `/stations/{id}/calibration` | Record calibration date |
| POST | `/demo/start` | Create isolated replay session |
| POST | `/demo/{id}/step` | Advance replay through real inference |
| GET | `/health` | Model and backend readiness |

## Train using historical Kolkata data

The download pipeline targets hourly temperature, surface pressure and humidity from the historical weather archive at latitude 22.57, longitude 88.36, from January 2023 to December 2025. The archive is gridded reanalysis, not raw station observations. Injected faults are synthetic labels.

```bash
python data/download_data.py
python data/inject_anomalies.py
python -m ml.train
```

This generates local CSVs and `ml/models/skyguard_model.pkl`. The untouched historical May window is not guaranteed to contain four days at 42–44°C. The optional `--synthetic-heatwave` mode creates a separate synthetic stress-test dataset; do not present it as a historical observation. For strict validation use `python -m ml.train --require-zero-heatwave-fpr`. The script reports failure if that validation target is not achieved.

To run with the historical model and matching data, set `SKYGUARD_MODEL_PATH=ml/models/skyguard_model.pkl`, `SKYGUARD_DEMO_CSV=data/kolkata_aws_injected.csv`, and a separate `SKYGUARD_DB_PATH=data/skyguard.db` in your shell (PowerShell uses `$env:NAME = "value"`), then run `python run_demo.py backend`. Do not mix database histories from different model versions.

## Reproduce integration tests

```bash
python -m backend.test_reliability
python -m backend.test_backend
python -m dashboard.test_dashboard
```

For retraining on a reproducible synthetic dataset, run `python -m ml.smoke_test` followed by `python -m ml.test_explain`. The smoke test regenerates the bundled fixture in place; preserve a copy if comparing results. More manual test commands and persistence details are in [Reliability](docs/RELIABILITY.md).

## Limitations and future work

- Historical-data download and independent real-heatwave evaluation have not been verified in the available execution environment. All published numerical results here are synthetic-fixture measurements.
- Model inference uses hourly data. The two-second dashboard cadence is replay speed, not two-second ML sampling resolution.
- Reading-level recall, especially slow drift, needs improvement. Confidence, health and maintenance recommendations are heuristic, not calibrated probabilities or trained failure forecasts.
- Backend and Plotly integration tests were executed on Python 3.13.5 with CPU PyTorch; the intended runtime is Python 3.11. Streamlit browser rendering was not verified because Streamlit was unavailable in the test environment.
- Single-worker local deployment is intended; authentication, concurrent-load validation, retention policy and independent hardware validation remain future work. The default launcher binds to loopback only.
- No physical sensor is connected in the bundled demo. Optional ESP32 integration is a future extension.

**Core principle:** unusual weather is not automatically faulty data.
