"""Durable append-only measurements and transactional SQLite event storage."""
from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
 station_id TEXT PRIMARY KEY, demo INTEGER NOT NULL,
 last_arrival REAL, timeout_active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS readings (
 id INTEGER PRIMARY KEY, station_id TEXT NOT NULL REFERENCES stations(station_id),
 timestamp TEXT NOT NULL, temperature_c REAL, pressure_hpa REAL, humidity_pct REAL,
 received_at REAL NOT NULL, result_json TEXT NOT NULL,
 UNIQUE(station_id, timestamp)
);
CREATE TABLE IF NOT EXISTS alerts (
 id INTEGER PRIMARY KEY, anomaly_id TEXT UNIQUE NOT NULL,
 station_id TEXT NOT NULL REFERENCES stations(station_id), timestamp TEXT NOT NULL,
 reading_id INTEGER REFERENCES readings(id), fault_type TEXT NOT NULL,
 severity TEXT NOT NULL, confidence REAL NOT NULL, result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS explanations (
 anomaly_id TEXT PRIMARY KEY REFERENCES alerts(anomaly_id), explanation TEXT NOT NULL,
 shap_values_json TEXT NOT NULL, details_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sensor_health (
 id INTEGER PRIMARY KEY, station_id TEXT NOT NULL REFERENCES stations(station_id),
 timestamp TEXT NOT NULL, kind TEXT NOT NULL, costs_json TEXT NOT NULL,
 residuals_json TEXT NOT NULL, drifts_json TEXT NOT NULL, scores_json TEXT
);
CREATE TABLE IF NOT EXISTS calibrations (
 id INTEGER PRIMARY KEY, station_id TEXT NOT NULL REFERENCES stations(station_id),
 calibrated_on TEXT NOT NULL, recorded_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_readings_station ON readings(station_id,id DESC);
CREATE INDEX IF NOT EXISTS ix_health_station ON sensor_health(station_id,id DESC);
CREATE INDEX IF NOT EXISTS ix_calibrations_station ON calibrations(station_id,id DESC);
CREATE INDEX IF NOT EXISTS ix_alerts_station ON alerts(station_id,id DESC);
CREATE TRIGGER IF NOT EXISTS raw_readings_immutable BEFORE UPDATE OF
 station_id,timestamp,temperature_c,pressure_hpa,humidity_pct,received_at ON readings
 BEGIN SELECT RAISE(ABORT,'Raw readings are immutable'); END;
"""


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class Database:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        c = sqlite3.connect(self.path, timeout=5)
        c.row_factory = sqlite3.Row
        try:
            c.execute('PRAGMA foreign_keys=ON')
            c.execute('PRAGMA synchronous=FULL')
            c.execute('PRAGMA busy_timeout=5000')
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    def _station(self, c, sid, demo):
        c.execute('INSERT OR IGNORE INTO stations(station_id,demo) VALUES (?,?)', (sid,int(demo)))

    def _health(self, c, sid, samples, scores, kind):
        for i, (ts,cost,res,drift) in enumerate(samples):
            c.execute('INSERT INTO sensor_health(station_id,timestamp,kind,costs_json,residuals_json,drifts_json,scores_json) VALUES (?,?,?,?,?,?,?)',
                      (sid,ts.isoformat(),kind if i==len(samples)-1 else 'timestamp_gap',dump(cost),dump(res),dump(drift),dump(scores) if i==len(samples)-1 else None))

    def _alert(self, c, result, reading_id=None):
        c.execute('INSERT INTO alerts(anomaly_id,station_id,timestamp,reading_id,fault_type,severity,confidence,result_json) VALUES (?,?,?,?,?,?,?,?)',
                  (result['anomaly_id'],result['station_id'],result['timestamp'],reading_id,result['fault_type'],result['severity'],result['confidence'],dump(result)))
        c.execute('INSERT INTO explanations VALUES (?,?,?,?)', (result['anomaly_id'],result['explanation'],dump(result['shap_values']),dump(result)))

    def save_reading(self, result, arrival, samples, scores, *, demo):
        sid = result['station_id']; raw = result['original_values']
        with self.connection() as c:
            self._station(c,sid,demo)
            cur = c.execute('INSERT INTO readings(station_id,timestamp,temperature_c,pressure_hpa,humidity_pct,received_at,result_json) VALUES (?,?,?,?,?,?,?)',
                          (sid,result['timestamp'],raw['temperature_c'],raw['pressure_hpa'],raw['humidity_pct'],arrival,dump(result)))
            if result['is_anomaly']:
                self._alert(c,result,cur.lastrowid)
            self._health(c,sid,samples,scores,'reading')
            c.execute('UPDATE stations SET last_arrival=?,timeout_active=0 WHERE station_id=?',(arrival,sid))
            return cur.lastrowid

    def save_timeout(self, result, sample, scores):
        with self.connection() as c:
            self._alert(c,result)
            self._health(c,result['station_id'],[sample],scores,'watchdog')
            c.execute('UPDATE stations SET timeout_active=1 WHERE station_id=?',(result['station_id'],))

    def save_calibration(self,sid,demo,day,arrival):
        with self.connection() as c:
            self._station(c,sid,demo)
            c.execute('INSERT INTO calibrations(station_id,calibrated_on,recorded_at) VALUES (?,?,?)',(sid,day.isoformat(),arrival))

    def latest_alerts(self):
        with self.connection() as c:
            return [json.loads(r[0]) for r in reversed(c.execute('SELECT result_json FROM alerts ORDER BY id DESC LIMIT 50').fetchall())]

    def live_ids(self):
        with self.connection() as c:
            return [r[0] for r in c.execute('SELECT station_id FROM stations WHERE demo=0 ORDER BY station_id')]

    def restore(self,sid):
        with self.connection() as c:
            station=c.execute('SELECT * FROM stations WHERE station_id=?',(sid,)).fetchone()
            if station is None: return None
            readings=c.execute('SELECT * FROM readings WHERE station_id=? ORDER BY id DESC LIMIT 240',(sid,)).fetchall()[::-1]
            health=c.execute('SELECT * FROM sensor_health WHERE station_id=? ORDER BY id DESC LIMIT 168',(sid,)).fetchall()[::-1]
            cal=c.execute('SELECT calibrated_on FROM calibrations WHERE station_id=? ORDER BY id DESC LIMIT 1',(sid,)).fetchone()
            return dict(station), [dict(r) for r in readings], [dict(r) for r in health], cal[0] if cal else None
