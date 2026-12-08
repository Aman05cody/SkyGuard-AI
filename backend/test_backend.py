"""Offline integration and latency test using explicitly synthetic data."""
import json
from tempfile import TemporaryDirectory
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from backend.main import create_app

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'demo_fixture'


def run():
    temp = TemporaryDirectory()
    app = create_app(FIXTURE/'skyguard_model.pkl', FIXTURE/'kolkata_aws_injected.csv', db_path=Path(temp.name)/'test.db')
    startup = perf_counter()
    with TestClient(app) as client:
        startup = (perf_counter()-startup)*1000
        assert client.get('/health').json()['status']=='ready'
        rows = []
        start = datetime(2025,6,15,12)
        def send(station, t, values):
            begin = perf_counter()
            res = client.post('/ingest',json=dict(zip(['station_id','timestamp','temperature_c','pressure_hpa','humidity_pct'],[station,t.isoformat(),*values])))
            wall=(perf_counter()-begin)*1000
            assert res.status_code==200, res.text
            data=res.json(); rows.append((data['latency_ms'],wall,data['fault_type']))
            return data
        assert send('KOL-001',start,[32,1008,65])['fault_type']=='Normal'
        spike=send('KOL-001',start+timedelta(hours=1),[55,1008,65]); assert spike['fault_type']=='Spike' and len(spike['top_features'])==2 and spike['corrected_value']
        assert send('KOL-002',start+timedelta(hours=1),[32,1008,65])['fault_type']=='Normal'
        drop=send('KOL-001',start+timedelta(hours=2),[None,None,None]); assert drop['fault_type']=='Dropout' and len(drop['corrected_value'])==3
        assert send('KOL-001',start+timedelta(hours=3),[32,-10,65])['fault_type']=='Out-of-Range'
        dup=client.post('/ingest',json={'station_id':'KOL-001','timestamp':(start+timedelta(hours=3)).isoformat(),'temperature_c':32,'pressure_hpa':1008,'humidity_pct':65}); assert dup.status_code==409
        bad=client.post('/ingest',json={'station_id':'KOL-001','timestamp':'2025-06-15T16:10:00','temperature_c':32,'pressure_hpa':1008,'humidity_pct':65}); assert bad.status_code==422
        assert client.get('/stations/unknown/health').status_code==404
        health=client.get('/stations/KOL-001/health').json(); assert 0<=health['health_score']<100 and health['days_since_calibration'] is None
        from backend.main import IST
        cal=(datetime.now(IST).date()-timedelta(days=78)).isoformat()
        h=client.post('/stations/KOL-002/calibration',json={'calibrated_on':cal}).json(); assert h['maintenance_prediction']=='Calibrate in 12 days'
        assert client.get('/alerts').json()[0]['fault_type']=='Out-of-Range'
        # Real 169-hour window and a mixture of rule/ML explanations.
        fixture=pd.read_csv(FIXTURE/'kolkata_aws_injected.csv'); fixture.timestamp=pd.to_datetime(fixture.timestamp)
        i=fixture.index[fixture.timestamp.eq(pd.Timestamp('2024-06-25 22:00'))][0]
        e=app.state.engine; s=e.station('BENCH',create=True); s.detector.history=fixture.iloc[i-168:i].copy(); s.last_timestamp=fixture.timestamp.iloc[i-1].to_pydatetime()
        for row in fixture.iloc[i:i+110].itertuples(index=False):
            send('BENCH',row.timestamp.to_pydatetime(),[None if pd.isna(v) else float(v) for v in row[1:]])
        # Exercise all remaining classifications with causal history pre-roll.
        examples = [('FROZEN-TEST','2024-05-31 23:00','Frozen'),
                    ('DRIFT-TEST','2024-06-20 16:00','Drift'),
                    ('HEAT-TEST','2024-05-02 13:00','Genuine Event')]
        for station, stamp, root in examples:
            i = int(fixture.index[fixture.timestamp.eq(pd.Timestamp(stamp))][0])
            state = e.station(station, create=True)
            state.detector.history = fixture.iloc[i-168:i].copy()
            state.last_timestamp = fixture.timestamp.iloc[i-1].to_pydatetime()
            row = fixture.iloc[i]
            result = send(station,row.timestamp.to_pydatetime(),[float(row[k]) for k in ['temperature_c','pressure_hpa','humidity_pct']])
            assert result['fault_type']==root, result
            if root=='Genuine Event':
                assert not result['is_anomaly'] and result['corrected_value'] is None
            else:
                assert result['is_anomaly'] and len(result['top_features'])==2
        # Force more than 50 alerts and verify ring-buffer capacity and ordering.
        for i in range(55):
            send('KOL-003',start+timedelta(hours=i),[None,None,None])
        alerts=client.get('/alerts').json(); assert len(alerts)==50 and len({a['anomaly_id'] for a in alerts})==50
        # SSE data and actual default cadence; TestClient buffers, so measure total.
        t=perf_counter(); r=client.get('/stream-demo',params={'start_at':'2024-06-25T21:00:00','limit':2}); elapsed=perf_counter()-t
        assert r.status_code==200 and r.headers['content-type'].startswith('text/event-stream') and elapsed>=1.9
        events=[json.loads(x[6:]) for x in r.text.splitlines() if x.startswith('data: ')]; assert len(events)==3 and events[1]['fault_type']=='Spike'
        assert events[0]['station_id']==events[1]['station_id']==r.headers['x-station-id']
        assert client.get('/stations/'+events[0]['station_id']+'/health').status_code==200
        assert client.get('/stream-demo',params={'start_at':'2030-01-01','limit':1}).status_code==422
        # Gap must be visible, and not expanded beyond bounded health cache.
        gap=send('KOL-002',start+timedelta(hours=5),[32,1008,65]); assert gap['gap_hours']==3
        def stats(values):
            return {'mean_ms':round(float(np.mean(values)),3),'p95_ms':round(float(np.percentile(values,95)),3),'max_ms':round(float(np.max(values)),3),'under_100_ms':int(np.sum(np.array(values)<100)),'count':len(values)}
        result={'source':'synthetic weather fixture', 'startup_ms':round(startup,2), 'handler':stats([x[0] for x in rows]), 'testclient_roundtrip':stats([x[1] for x in rows]), 'sse_two_readings_seconds':round(elapsed,3), 'passed':True}
        for category in sorted({x[2] for x in rows}):
            result.setdefault('by_fault',{})[category]=stats([x[0] for x in rows if x[2]==category])
        (ROOT/'backend/test_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2))

if __name__=='__main__':
    run()
