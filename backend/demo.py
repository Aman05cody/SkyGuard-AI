"""Pull-based replay for dashboards; labels choose windows, never inference."""
from time import monotonic
from uuid import uuid4
import os
from pathlib import Path

import pandas as pd
from fastapi import HTTPException
from backend.main import Reading, SENSORS, number


def start_demo(engine, scenario):
    frame = engine.demo_frame
    if frame is None:
        raise HTTPException(503, 'Demo CSV missing. Configure SKYGUARD_DEMO_CSV.')
    n = len(frame)
    start, stop = 0, min(n, 120)
    source = 'unverified replay'
    truth_path = Path(os.getenv('SKYGUARD_DEMO_TRUTH', str(engine.csv_path.with_name('ground_truth.csv'))))
    if scenario != 'baseline':
        if not truth_path.is_file():
            raise HTTPException(503, 'Matching ground_truth.csv is required to select demo scenarios.')
        try:
            truth = pd.read_csv(truth_path)
            kind = {'spike': 'SPIKE', 'frozen': 'FROZEN', 'heatwave': 'HEATWAVE'}[scenario]
            events = truth.loc[truth.fault_type.eq(kind)].sort_values('start_timestamp')
            if events.empty:
                raise ValueError(f'No {kind} event in annotations')
            event = events.iloc[0]
            a = int(frame.timestamp.searchsorted(pd.Timestamp(event.start_timestamp)))
            b = int(frame.timestamp.searchsorted(pd.Timestamp(event.end_timestamp_exclusive)))
            if a >= n or b <= a or frame.timestamp.iloc[a] != pd.Timestamp(event.start_timestamp):
                raise ValueError('Annotation does not match replay timestamps')
            source = str(event.get('source', 'unspecified'))
            if scenario == 'heatwave':
                temperatures = frame.temperature_c.iloc[a:b]
                hot = temperatures[temperatures >= 39]
                peak = int(hot.index[0]) if not hot.empty else int(temperatures.idxmax())
                start = max(a, peak - 4)
                stop = min(b, start + 36)
            else:
                start = max(0, a-3)
                stop = min(n, b+3)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise HTTPException(422, f'Invalid demo annotations: {exc}') from exc
    station_id = 'demo-'+uuid4().hex
    state = engine.station(station_id, create=True, demo=True)
    with state.lock:
        state.streaming = False  # idle pull sessions may be evicted at cache capacity
        if start:
            state.detector.history = frame.iloc[max(0,start-168):start].copy()
            state.last_timestamp = frame.timestamp.iloc[start-1].to_pydatetime()
        state.playback = {'cursor': start, 'stop': stop, 'start': start, 'next_at': 0.,
                          'scenario': scenario, 'source': source}
    return {'station_id': station_id, 'scenario': scenario, 'source': source,
            'total': stop-start, 'start_timestamp': frame.timestamp.iloc[start].isoformat()}


def step_demo(engine, station_id, *, interval=2.):
    state = engine.station(station_id)
    with state.lock:
        p = state.playback
        if not state.demo or p is None:
            raise HTTPException(404, 'Not a dashboard demo session')
        if p['cursor'] >= p['stop']:
            return {'reading': None, 'done': True, 'position': p['stop']-p['start'], 'total': p['stop']-p['start']}
        if monotonic() < p['next_at']:
            return {'reading': None, 'done': False, 'position': p['cursor']-p['start'], 'total': p['stop']-p['start']}
        row = engine.demo_frame.iloc[p['cursor']]
        reading = Reading(station_id=station_id, timestamp=row.timestamp,
                          **{s:number(row[s]) for s in SENSORS})
        began = monotonic()
        result = engine.process(reading, demo=True)
        p['cursor'] += 1
        p['next_at'] = began + interval
        return {'reading': result.model_dump(), 'done': p['cursor'] >= p['stop'],
                'position': p['cursor']-p['start'], 'total': p['stop']-p['start']}
