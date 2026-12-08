# SkyGuard AI — Phase 6

Personal weather intelligence project using temperature, surface pressure and relative humidity. Hybrid anomaly detection, physics-aware event verification, SHAP and causal imputation are unchanged at the ML layer; the backend now provides durable SQLite storage, recovery-aware alert deduplication and an autonomous communication watchdog.

## Run (Python 3.11, Windows PowerShell)

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
$env:SKYGUARD_MODEL_PATH = "demo_fixture/skyguard_model.pkl"
$env:SKYGUARD_DEMO_CSV = "demo_fixture/kolkata_aws_injected.csv"
$env:SKYGUARD_DB_PATH = "data/skyguard.db"
uvicorn backend.main:app --reload
```

The bundled offline fixture is synthetic, not actual historical weather. To train on the actual historical archive, run `python data/download_data.py`, `python data/inject_anomalies.py`, `python -m ml.train`, then set `SKYGUARD_MODEL_PATH=ml/models/skyguard_model.pkl` and `SKYGUARD_DEMO_CSV=data/kolkata_aws_injected.csv`. Use only trusted model files. Preserve your existing CSVs, model, and database when updating. Keep different database paths for independent experiments/model versions.

In a second terminal activate the environment and run `python -m streamlit run dashboard/app.py`. Dashboard at http://localhost:8501, API docs at http://127.0.0.1:8000/docs.

## Persistence

SQLite is included in Python; no extra package. The database is created automatically. WAL mode, foreign keys, synchronous FULL, busy timeout and indexed station history queries. Each accepted reading (including a null packet or demo reading), any alert, its explanation and health samples are committed together before the response or cache publication. Raw sensor values have dedicated columns and an immutable-update trigger. Corrections are separate in result JSON. A failed write rolls back detector history, health and timestamp; the server returns 503 for SQLite errors. A timeout alert has a null reading_id and does not create a fabricated raw reading.

Tables: readings, alerts, explanations, sensor_health, calibrations, stations (liveness metadata). On restart: latest 50 global alerts, up to 168 health samples and 240 recent readings per live station, reconstruct the last 169 hourly observations, restore calibration dates and timeout latches. Archived demo station history is loaded on demand; playback sessions themselves are not resumed. No per-reading historical SELECT for a cached station. All stored alerts remain in SQLite, but /alerts returns only the last 50 globally, optionally filtered by station. Health samples for historical timestamp gaps and watchdog events are explicitly marked; gaps beyond the 168-slot window are not expanded in full. Watchdog timeout health samples use wall-clock event time; sensor readings use observation time. Health scores, drift slope and maintenance are heuristic. `latency_ms` in reading results measures pre-commit processing; actual request round-trip includes persistence. Use the integration benchmark for end-to-end timing. No hard 100 ms guarantee.

## Reliability

- Spike recovery: inspect the last three accepted packets' alerts for the same sensor. Require a return close to the stored pre-spike baseline, opposite jump direction, prior value close to the peak, consecutive hourly timestamps and no independent large jump in another channel. Tolerances are 3 C, 4 hPa and 8 percentage points. Preserve the original statistical score and original classifier output for audit. Suppressed recovery is recorded as Normal with `status=Recovered - Spike`, `recovery_suppressed=true` and `recovery_of` pointing to the earlier alert. A distinct new spike can still alert. This is a backend heuristic, not an ML retraining or universal guarantee against compound faults.
- Watchdog: default expected arrival interval 3600 seconds, timeout three intervals, poll every 5 seconds (or shorter for test configurations). `SKYGUARD_EXPECTED_INTERVAL_SECONDS` and `SKYGUARD_WATCHDOG_POLL_SECONDS` configure these. Arrival time is wall-clock time, not the reading timestamp; timestamps are still hourly IST. A timeout produces one Critical Dropout alert per silence episode. The latch is stored in SQLite and cleared by a new accepted packet. No duplicate alert merely because the server restarts. Stations must have sent at least one accepted packet. Demo IDs are exempt, including paused playback. No diagnosis of the exact network failure is implied. A one-feature exact analytical SHAP value explains the deterministic timeout rule, not the ML models. Polling delay, server downtime, clock changes or load can delay detection.

## Manual reliability tests

Use a new database for testing. In PowerShell, set `$env:SKYGUARD_DB_PATH = "data/reliability_manual.db"` and `$env:SKYGUARD_EXPECTED_INTERVAL_SECONDS = "3600"`, then start Uvicorn as above. In Git Bash, use a fresh station ID on repeated runs:

```bash
curl -s -X POST http://127.0.0.1:8000/ingest -H 'Content-Type: application/json' -d '{"station_id":"REC-001","timestamp":"2025-06-15T12:00:00","temperature_c":32,"pressure_hpa":1008,"humidity_pct":65}'
curl -s -X POST http://127.0.0.1:8000/ingest -H 'Content-Type: application/json' -d '{"station_id":"REC-001","timestamp":"2025-06-15T13:00:00","temperature_c":55,"pressure_hpa":1008,"humidity_pct":65}'
curl -s -X POST http://127.0.0.1:8000/ingest -H 'Content-Type: application/json' -d '{"station_id":"REC-001","timestamp":"2025-06-15T14:00:00","temperature_c":32,"pressure_hpa":1008,"humidity_pct":65}'
curl -s 'http://127.0.0.1:8000/alerts?station_id=REC-001'
```

Expect one Spike alert with the bundled synthetic model. Stop the server with Ctrl+C, restart with the same DB path, and repeat the GET; the alert and health window remain. For a separate watchdog test, stop the server, set `$env:SKYGUARD_DB_PATH = "data/watchdog_manual.db"`, `$env:SKYGUARD_EXPECTED_INTERVAL_SECONDS = "2"`, `$env:SKYGUARD_WATCHDOG_POLL_SECONDS = "0.25"`, restart, and use Git Bash:

```bash
curl -s -X POST http://127.0.0.1:8000/ingest -H 'Content-Type: application/json' -d '{"station_id":"WATCH-001","timestamp":"2025-06-15T12:00:00","temperature_c":32,"pressure_hpa":1008,"humidity_pct":65}'
sleep 7
curl -s 'http://127.0.0.1:8000/alerts?station_id=WATCH-001'
curl -s 'http://127.0.0.1:8000/stations/WATCH-001/health'
```

Expect a Critical Dropout with source=watchdog and communication_status=offline. Restore expected arrival interval to 3600 and remove the poll override for ordinary operation. The short timeout tests arrival timing only, not subhourly ML inference.

## Automated tests

`python -m backend.test_reliability` creates isolated temporary SQLite databases and exercises fresh application lifespans, raw immutability, exact restoration, deduplication, watchdog, rearming and API latency. `python -m backend.test_backend` and `python -m dashboard.test_dashboard` use temporary DBs as well. Reports are generated by the tests. Local tests use Python 3.13.5 CPU, intended Python 3.11 deployment. Streamlit browser rendering and historical-data validation remain unverified. Use a single Uvicorn worker; no distributed cache coordination or authentication. SQLite writes are synchronous and the database grows with ingestion; back up the DB using SQLite's backup API or a stopped server (include WAL if applicable). No automatic retention/deletion.
