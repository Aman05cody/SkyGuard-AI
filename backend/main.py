"""SkyGuard AI: durable hourly inference, cache, replay and communication watchdog."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import json
import math
import logging
import sqlite3
import os
from pathlib import Path
from threading import RLock
from time import perf_counter, monotonic, time
from uuid import uuid4
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from ml.detector import MODEL_PATH, SENSORS, SkyGuardDetector, timeline, LOW, HIGH
from backend.database import Database

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
IST = ZoneInfo('Asia/Kolkata')
MAX_STATIONS = 128
HEALTH_WINDOW = 168
CALIBRATION_INTERVAL_DAYS = 90  # configurable operational policy, not learned
SEVERITY_COST = {'Low': .15, 'Medium': .35, 'High': .65, 'Critical': 1.0}


class Reading(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    station_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    timestamp: datetime
    temperature_c: float | None
    pressure_hpa: float | None
    humidity_pct: float | None

    @field_validator('timestamp')
    @classmethod
    def normalize_timestamp(cls, value):
        if value.tzinfo is not None:
            value = value.astimezone(IST).replace(tzinfo=None)
        if value.minute or value.second or value.microsecond:
            raise ValueError('Use hourly IST readings (minutes and seconds must be zero)')
        return value


class Calibration(BaseModel):
    model_config = ConfigDict(extra='forbid')
    calibrated_on: date


class DemoStart(BaseModel):
    scenario: Literal["baseline", "spike", "frozen", "heatwave"] = "baseline"


class IngestResult(BaseModel):
    is_anomaly: bool
    fault_type: str
    severity: str
    confidence: float
    explanation: str
    corrected_value: dict[str, float] | None
    latency_ms: float
    station_id: str
    timestamp: str
    anomaly_id: str | None
    status: str
    confidence_is_calibrated: bool
    original_values: dict[str, float | None]
    shap_values: dict[str, float]
    top_features: list[dict]
    shap_scope: str | None
    ensemble_score: float
    anomaly_score: float
    gap_hours: int
    parameter: str | list[str] | None = None
    correction_status: str
    source: str = "reading"
    recovery_suppressed: bool = False
    recovery_of: str | None = None
    spike_reference: dict | None = None
    original_model_fault: str | None = None
    shap_base_value: float | None = None
    shap_explained_score: float | None = None
    shap_status: str | None = None
    imputation: dict | None = None
    received_at: str | None = None


def number(v):
    return float(v) if v is not None and np.isfinite(v) else None


class Station:
    def __init__(self, artifact, *, demo=False):
        self.detector = SkyGuardDetector(artifact)
        self.lock = RLock()
        self.samples = deque(maxlen=HEALTH_WINDOW)
        self.readings = deque(maxlen=240)
        self.playback = None
        self.last_timestamp = None
        self.calibrated_on = None
        self.demo = demo
        self.streaming = demo
        self.last_arrival = None
        self.timeout_active = False

    def record(self, ts, raw, pred, affected, gap_hours):
        # Represent elapsed missing hours in the rolling health window. No fake
        # measurement or correction is recorded as accepted data.
        for i in range(min(gap_hours, HEALTH_WINDOW)):
            missing_ts = ts - timedelta(hours=min(gap_hours, HEALTH_WINDOW)-i)
            self.samples.append((missing_ts, [1.0]*3, [None]*3, [False]*3))
        costs, residuals, drifts = [], [], []
        for j, sensor in enumerate(SENSORS):
            flagged = sensor in affected and bool(pred['is_anomaly'])
            costs.append(SEVERITY_COST.get(pred['severity'], 0.) if flagged else 0.)
            expected = pred['expected_'+sensor]
            drift = flagged and pred['root_cause'] == 'Drift'
            drifts.append(drift)
            # Include suspect drift points for slope; exclude spikes, stuck values,
            # invalid values, missing values and recognized extreme weather.
            residuals.append(raw[j]-expected if raw[j] is not None and
                             (not pred['is_anomaly'] or drift) and not pred['heat_guard'] else None)
        self.samples.append((ts, costs, residuals, drifts))
        self.last_timestamp = ts

    def health(self):
        with self.lock:
            data = list(self.samples)
            last = self.last_timestamp
            calibrated = self.calibrated_on
        # Demo uses replay event time; real station calibration age uses IST today.
        as_of = last.date() if self.demo and last else datetime.now(IST).date()
        age = (as_of-calibrated).days if calibrated is not None else None
        if age is not None and age < 0:
            age = None
        sensors = {}
        for j, sensor in enumerate(SENSORS):
            costs = [x[1][j] for x in data]
            score = round(max(0., 100.-100.*(.65*np.mean(costs)+.35*max(costs[-3:]))), 1) if costs else None
            daily = {}
            for ts, _, residual, _ in data:
                if residual[j] is not None:
                    daily.setdefault(ts.date(), []).append(residual[j])
            days = sorted(d for d in daily if len(daily[d]) >= 12)
            slope = None
            if len(days) >= 3:
                slope = float(np.polyfit([(d-days[0]).days for d in days],
                                         [np.median(daily[d]) for d in days], 1)[0])
            drift_hits = sum(x[3][j] for x in data)
            trend = 'insufficient data' if slope is None else ('rising' if slope > [.2,.3,1.][j] else 'falling' if slope < -[.2,.3,1.][j] else 'stable')
            sensors[sensor] = {'health_score': score, 'status': 'Unknown' if score is None else 'Healthy' if score>=90 else 'Degraded' if score>=65 else 'Faulty',
                               'drift_trend': trend, 'residual_slope_per_day': round(slope, 4) if slope is not None else None,
                               'drift_alert_readings': drift_hits, 'days_since_calibration': age}
        scores = [s['health_score'] for s in sensors.values() if s['health_score'] is not None]
        score = min(scores) if scores else None
        drift_confirmations = sum(s['drift_alert_readings'] for s in sensors.values())
        due = max(0, CALIBRATION_INTERVAL_DAYS-age) if age is not None else None
        if score is not None and score < 65:
            maintenance = 'Inspect sensor now; verify calibration'
        elif drift_confirmations >= 3:
            maintenance = 'Inspect suspected drift; calibrate after verification'
        elif due is None:
            maintenance = 'Calibration date unknown; record last calibration'
        elif due == 0:
            maintenance = 'Calibration due now'
        else:
            maintenance = f'Calibrate in {due} days'
        return {'health_score': score, 'sensor_health': sensors,
                'drift_trend': {k:v['drift_trend'] for k,v in sensors.items()},
                'days_since_calibration': age, 'last_calibrated_on': calibrated.isoformat() if calibrated else None,
                'maintenance_prediction': maintenance, 'scheduled_calibration_in_days': due,
                'maintenance_method': 'heuristic health and residual trends; 90-day schedule, not a trained failure forecast',
                'samples_in_window': len(data), 'last_timestamp': last.isoformat() if last else None,
                'as_of_date': as_of.isoformat(), 'demo': self.demo,
                'residual_history': [{'timestamp': ts.isoformat(), **dict(zip(SENSORS, residuals))} for ts, _, residuals, _ in data]}


class Engine:
    def __init__(self, model_path, csv_path, db_path, expected_interval):
        self.db = Database(db_path)
        self.expected_interval = expected_interval
        torch.set_num_threads(1)
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(f'Model not found: {model_path}. Run python -m ml.train or configure SKYGUARD_MODEL_PATH.')
        self.artifact = SkyGuardDetector.load(self.model_path).artifact
        self.stations = {}
        self.lock = RLock()
        self.alerts = deque(self.db.latest_alerts(), maxlen=50)
        self.csv_path = Path(csv_path)
        self.demo_frame = None
        if self.csv_path.is_file():
            self.demo_frame = timeline(pd.read_csv(self.csv_path))
        # Warm both SHAP paths before readiness; never publish warmup alerts.
        d = SkyGuardDetector(self.artifact)
        for h, values in enumerate([(32.,1008.,65.), (55.,1008.,65.), (None,None,None), (150.,1008.,65.)]):
            d.update(datetime(2025,6,15,h), *values)

        for sid in self.db.live_ids():
            self.stations[sid] = self.restore_station(sid)

    def restore_station(self, sid):
        restored = self.db.restore(sid)
        if restored is None:
            return None
        meta, readings, health, calibrated = restored
        state = Station(self.artifact, demo=bool(meta['demo']))
        state.streaming = False
        state.last_arrival = meta['last_arrival']
        state.timeout_active = bool(meta['timeout_active'])
        state.calibrated_on = date.fromisoformat(calibrated) if calibrated else None
        for row in readings:
            state.readings.append(json.loads(row['result_json']))
        if readings:
            state.last_timestamp = datetime.fromisoformat(readings[-1]['timestamp'])
            cutoff = state.last_timestamp - timedelta(hours=168)
            frame = pd.DataFrame([{k:r[k] for k in ('timestamp',*SENSORS)} for r in readings if datetime.fromisoformat(r['timestamp'])>=cutoff])
            state.detector.history = timeline(frame)
        for row in health:
            state.samples.append((datetime.fromisoformat(row['timestamp']),json.loads(row['costs_json']),json.loads(row['residuals_json']),json.loads(row['drifts_json'])))
        return state

    def station(self, station_id, *, create=False, demo=False):
        with self.lock:
            if station_id in self.stations:
                return self.stations[station_id]
            restored = self.restore_station(station_id)
            if restored is None and not create:
                raise HTTPException(404, 'Unknown station')
            if len(self.stations) >= MAX_STATIONS:
                idle = next((k for k,v in self.stations.items() if v.demo and not v.streaming), None)
                if idle is None:
                    raise HTTPException(503, 'Station cache capacity reached')
                del self.stations[idle]
            station = restored if restored is not None else Station(self.artifact, demo=demo)
            self.stations[station_id] = station
            return station

    @staticmethod
    def recovery_reference(state, pred, raw, ts, previous_history):
        """Only suppress a reversal towards the pre-spike baseline, never a new jump away."""
        if pred['root_cause'] != 'Spike' or pred['sensor'] not in SENSORS:
            return None
        if previous_history is None or previous_history.empty:
            return None
        sensor = pred['sensor']; j = SENSORS.index(sensor)
        last = previous_history.iloc[-1]
        if pd.Timestamp(ts)-last.timestamp != pd.Timedelta(hours=1):
            return None
        prev = np.array([last[k] for k in SENSORS],dtype=float)
        cur = np.asarray(raw,dtype=float)
        thresholds = np.array([12.,15.,32.])
        tolerance = np.array([3.,4.,8.])
        if not np.isfinite(prev).all() or not np.isfinite(cur).all():
            return None
        # Preserve simultaneous independent spikes in other channels.
        if np.any(np.delete(np.abs(cur-prev)>=thresholds,j)):
            return None
        for event in reversed(list(state.readings)[-3:]):
            ref = event.get('spike_reference')
            if not event['is_anomaly'] or event['fault_type']!='Spike' or not ref or ref['sensor']!=sensor:
                continue
            baseline, peak = ref['baseline'], ref['peak']
            if (abs(cur[j]-baseline)<=tolerance[j]
                    and abs(prev[j]-peak)<=tolerance[j]
                    and (prev[j]-baseline)*(cur[j]-prev[j])<0
                    and abs(prev[j]-baseline)>=thresholds[j]-tolerance[j]):
                # Do not associate an already resolved incident with a later jump.
                following = [r for r in state.readings if r['timestamp']>event['timestamp']]
                if any(r.get('recovery_of')==event['anomaly_id'] or not r['is_anomaly'] for r in following):
                    continue
                return event['anomaly_id']
        return None

    def process(self, reading, *, demo=False):
        started = perf_counter()
        arrival = time()  # arrival wall clock, independent of historical event timestamp
        if reading.station_id.startswith('demo-') and not demo:
            raise HTTPException(422, 'demo- station IDs are reserved')
        state = self.station(reading.station_id, create=True, demo=demo)
        with state.lock:
            ts = reading.timestamp
            if state.last_timestamp is not None and ts <= state.last_timestamp:
                raise HTTPException(409, 'Duplicate or out-of-order timestamp')
            gap = max(0, int((ts-state.last_timestamp).total_seconds()/3600)-1) if state.last_timestamp else 0
            raw = [getattr(reading,s) for s in SENSORS]
            previous_history = state.detector.history
            previous_samples = state.samples.copy()
            previous_timestamp = state.last_timestamp
            try:
                pred = state.detector.update(ts, *raw)
                details = pred['explanation_details']
                recovery = self.recovery_reference(state,pred,raw,ts,previous_history)
                reference = None
                original_fault = pred['root_cause']
                if recovery:
                    pred.update(is_anomaly=False,root_cause='Normal',severity='None',status='Recovered - Spike',anomaly_score=0.,heat_guard=False)
                    details = dict(details, anomaly_id=None, fault_type='Normal', severity='None', confidence=0.,
                                   parameter=None, corrected_values={}, correction_status='not_required', imputation={},
                                   shap_values={},top_features=[],shap_scope=None,shap_base_value=None,shap_explained_score=None,shap_status='not_required',
                                   explanation='Reading returned near the pre-spike baseline; the reverse jump is a recovery, not a second spike.\nOriginal statistical score retained for audit.')
                elif original_fault=='Spike' and pred['sensor'] in SENSORS and previous_history is not None and not previous_history.empty:
                    sensor=pred['sensor']; last=previous_history.iloc[-1]; baseline=number(last[sensor])
                    j=SENSORS.index(sensor)
                    if baseline is not None and LOW[j]<=baseline<=HIGH[j] and pd.Timestamp(ts)-last.timestamp==pd.Timedelta(hours=1):
                        reference={'sensor':sensor,'baseline':baseline,'peak':raw[j]}
                affected = set(str(pred['sensor']).split(';')) & set(SENSORS)
                if pred['is_anomaly'] and not affected:
                    affected = set(SENSORS)
                state.record(ts, raw, pred, affected, gap)
                anomaly_id = f"{reading.station_id}:{details['anomaly_id']}" if details['anomaly_id'] else None
                out = IngestResult(is_anomaly=bool(pred['is_anomaly']), fault_type=details['fault_type'], severity=details['severity'],
                                   confidence=details['confidence'], explanation=details['explanation'],
                                   corrected_value=details['corrected_values'] or None, latency_ms=round((perf_counter()-started)*1000,3),
                                   station_id=reading.station_id, timestamp=details['timestamp'], anomaly_id=anomaly_id,
                                   status=pred['status'], confidence_is_calibrated=details['confidence_is_calibrated'],
                                   original_values=details['original_values'], shap_values=details['shap_values'],
                                   top_features=details['top_features'], shap_scope=details['shap_scope'],
                                   ensemble_score=pred['ensemble_score'], anomaly_score=pred['anomaly_score'],
                                   gap_hours=gap, correction_status=details['correction_status'], parameter=details['parameter'],
                                   recovery_suppressed=bool(recovery),recovery_of=recovery,spike_reference=reference,
                                   original_model_fault=original_fault,shap_base_value=details.get('shap_base_value'),
                                   shap_explained_score=details.get('shap_explained_score'),shap_status=details.get('shap_status'),
                                   imputation=details.get('imputation'),received_at=datetime.fromtimestamp(arrival,IST).isoformat())
                data = out.model_dump()
                new_samples = list(state.samples)[-min(HEALTH_WINDOW,gap+1):]
                # Commit raw reading, alert, explanation and health atomically before publishing.
                with self.lock:
                    self.db.save_reading(data,arrival,new_samples,state.health()['sensor_health'],demo=demo)
                    if out.is_anomaly: self.alerts.append(data)
                state.readings.append(data)
                state.last_arrival = arrival
                state.timeout_active = False
                return out
            except Exception as exc:
                state.detector.history = previous_history
                state.samples = previous_samples
                state.last_timestamp = previous_timestamp
                if isinstance(exc,sqlite3.Error):
                    log.exception('Reading persistence failed')
                    raise HTTPException(503,'Could not durably save reading; retry') from exc
                raise

    def check_watchdog(self):
        """Persist one communication incident per silence episode, even without a packet."""
        with self.lock:
            stations = list(self.stations.items())
        for sid,state in stations:
            if state.demo: continue
            with state.lock:
                now = time()
                if state.last_arrival is None or state.timeout_active or now-state.last_arrival < 3*self.expected_interval:
                    continue
                stamp = datetime.fromtimestamp(now,IST).replace(tzinfo=None)
                # Exact one-feature Shapley value for f(timeout)=100*timeout, reference=0.
                # This is transport evidence; no fictitious ML input or raw packet.
                feature = 'communication_timeout'
                result = IngestResult(is_anomaly=True,fault_type='Dropout',severity='Critical',confidence=100.,
                    explanation=f'No packet arrived for {now-state.last_arrival:.1f} seconds (3 expected intervals = {3*self.expected_interval:g} seconds).\nCommunication timeout rule contributed 100%; cause of silence is not yet verified.',
                    corrected_value=None,latency_ms=0.,station_id=sid,timestamp=stamp.isoformat(),anomaly_id=f'{sid}:timeout:{uuid4().hex}',
                    status='Communication Timeout',confidence_is_calibrated=False,original_values=dict.fromkeys(SENSORS),
                    shap_values={feature:100.},top_features=[{'feature':feature,'name':'Communication timeout','shap_value':100.,'contribution_pct':100.,'direction':'raises'}],
                    shap_scope='communication_timeout_rule',shap_base_value=0.,shap_explained_score=100.,shap_status='computed_exact_analytical',
                    ensemble_score=0.,anomaly_score=100.,gap_hours=0,parameter=list(SENSORS),correction_status='not_available',source='watchdog',
                    received_at=None)
                sample = (stamp,[1.]*3,[None]*3,[False]*3)
                previous = state.samples.copy()
                state.samples.append(sample)
                try:
                    data=result.model_dump()
                    with self.lock:
                        self.db.save_timeout(data,sample,state.health()['sensor_health'])
                        self.alerts.append(data)
                    state.timeout_active=True
                except Exception:
                    state.samples=previous
                    log.exception('Watchdog persistence failed for %s; will retry',sid)


def create_app(model_path=None, demo_csv=None, *, demo_interval=2.0, db_path=None, expected_interval=None, watchdog_poll=None):
    @asynccontextmanager
    async def lifespan(app):
        interval=float(expected_interval if expected_interval is not None else os.environ.get('SKYGUARD_EXPECTED_INTERVAL_SECONDS','3600'))
        poll=float(watchdog_poll if watchdog_poll is not None else os.environ.get('SKYGUARD_WATCHDOG_POLL_SECONDS',str(min(5.,interval/4)))) if interval>0 else 0.
        if not math.isfinite(interval) or interval<=0 or not math.isfinite(poll) or poll<=0:
            raise ValueError('Expected interval and watchdog poll must be finite positive seconds')
        app.state.engine = await run_in_threadpool(Engine,
            model_path or os.environ.get('SKYGUARD_MODEL_PATH', str(MODEL_PATH)),
            demo_csv or os.environ.get('SKYGUARD_DEMO_CSV', str(ROOT/'data/kolkata_aws_injected.csv')),
            db_path or os.environ.get('SKYGUARD_DB_PATH',str(ROOT/'data/skyguard.db')),interval)
        stop = asyncio.Event()
        async def watch():
            while not stop.is_set():
                try:
                    await run_in_threadpool(app.state.engine.check_watchdog)
                except Exception:
                    log.exception('Watchdog scan failed')
                try:
                    await asyncio.wait_for(stop.wait(),timeout=poll)
                except asyncio.TimeoutError:
                    pass
        task = asyncio.create_task(watch())
        try:
            yield
        finally:
            stop.set()
            await task

    app = FastAPI(title='SkyGuard AI', version='0.6.0', lifespan=lifespan)

    @app.get('/health')
    def ready(request: Request):
        e = request.app.state.engine
        return {'status':'ready', 'model_source':e.artifact.get('data_source','unspecified'), 'demo_available':e.demo_frame is not None,
                'sampling_interval_minutes':60, 'latency_target_ms':100, 'storage':'sqlite_wal', 'expected_interval_seconds':e.expected_interval, 'dropout_timeout_seconds':3*e.expected_interval}

    @app.post('/ingest', response_model=IngestResult)
    def ingest(reading: Reading, request: Request):
        return request.app.state.engine.process(reading)

    @app.get('/alerts')
    def alerts(request: Request, station_id: str | None = None):
        e = request.app.state.engine
        with e.lock:
            return [x for x in reversed(e.alerts) if station_id is None or x['station_id']==station_id]

    @app.get('/stations/{id}/health')
    def station_health(id: str, request: Request):
        e=request.app.state.engine
        state=e.station(id)
        with state.lock:
            return {'station_id': id, **state.health(), 'communication_status':'demo' if state.demo else 'offline' if state.timeout_active else 'online' if state.last_arrival is not None else 'unknown', 'last_received_at':datetime.fromtimestamp(state.last_arrival,IST).isoformat() if state.last_arrival is not None else None, 'expected_interval_seconds':e.expected_interval}

    @app.post('/stations/{id}/calibration')
    def calibrate(id: str, body: Calibration, request: Request):
        state = request.app.state.engine.station(id)
        with state.lock:
            as_of = state.last_timestamp.date() if state.demo and state.last_timestamp else datetime.now(IST).date()
            if body.calibrated_on > as_of:
                raise HTTPException(422, 'Calibration date cannot be in the future')
            try:
                request.app.state.engine.db.save_calibration(id,state.demo,body.calibrated_on,time())
            except sqlite3.Error as exc:
                raise HTTPException(503,'Could not durably save calibration') from exc
            state.calibrated_on = body.calibrated_on
        return {'station_id':id, **state.health()}

    @app.get('/stream-demo')
    async def stream_demo(request: Request, start_at: datetime | None = None,
                          limit: int = Query(100, ge=1, le=26304)):
        e = request.app.state.engine
        frame = e.demo_frame
        if frame is None:
            raise HTTPException(503, 'Injected demo CSV missing. Run data/inject_anomalies.py or set SKYGUARD_DEMO_CSV.')
        if start_at is not None and start_at.tzinfo is not None:
            start_at = start_at.astimezone(IST).replace(tzinfo=None)
        index = int(frame.timestamp.searchsorted(pd.Timestamp(start_at))) if start_at else 0
        if index >= len(frame):
            raise HTTPException(422, 'start_at is beyond the available CSV')
        station_id = 'demo-'+uuid4().hex
        state = e.station(station_id, create=True, demo=True)
        # Seed only preceding raw readings, never future values or truth labels.
        if index:
            state.detector.history = frame.iloc[max(0,index-168):index].copy()
            state.last_timestamp = frame.timestamp.iloc[index-1].to_pydatetime()

        async def events():
            deadline = monotonic()
            try:
                for row in frame.iloc[index:index+limit].itertuples(index=False):
                    if await request.is_disconnected():
                        break
                    await asyncio.sleep(max(0.,deadline-monotonic()))
                    if await request.is_disconnected():
                        break
                    reading = Reading(station_id=station_id, timestamp=row.timestamp,
                                      **{s:number(getattr(row,s)) for s in SENSORS})
                    out = await run_in_threadpool(lambda: e.process(reading, demo=True))
                    payload = out.model_dump_json()
                    yield f'id: {row.timestamp.isoformat()}\nevent: reading\ndata: {payload}\n\n'
                    deadline += demo_interval
                    if deadline < monotonic():
                        deadline = monotonic()+demo_interval
                yield 'event: end\ndata: '+json.dumps({'station_id':station_id})+'\n\n'
            finally:
                with e.lock:
                    state.streaming = False
        return StreamingResponse(events(), media_type='text/event-stream', headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no','X-Station-ID':station_id})

    @app.get('/stations')
    def station_list(request: Request):
        e = request.app.state.engine
        with e.lock:
            return sorted(k for k, v in e.stations.items() if not v.demo)

    @app.get('/stations/{id}/readings')
    def station_readings(id: str, request: Request, limit: int = Query(120, ge=1, le=240)):
        state = request.app.state.engine.station(id)
        with state.lock:
            return list(state.readings)[-limit:]

    @app.post('/demo/start')
    def start_playback(body: DemoStart, request: Request):
        from backend.demo import start_demo
        return start_demo(request.app.state.engine, body.scenario)

    @app.post('/demo/{id}/step')
    def step_playback(id: str, request: Request):
        from backend.demo import step_demo
        return step_demo(request.app.state.engine, id, interval=demo_interval)

    return app


app = create_app()
