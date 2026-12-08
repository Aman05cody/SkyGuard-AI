"""Real SQLite and API integration tests using the bundled synthetic fixture."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep, perf_counter
import json, sqlite3
import numpy as np
from fastapi.testclient import TestClient
from backend.main import create_app, IST
ROOT=Path(__file__).resolve().parents[1]; FIX=ROOT/'demo_fixture'

def run():
    report={}; latency=[]
    with TemporaryDirectory() as tmp:
        db=Path(tmp)/'test.db'
        def make(interval=3600):
            return create_app(FIX/'skyguard_model.pkl',FIX/'kolkata_aws_injected.csv',db_path=db,expected_interval=interval,watchdog_poll=.1,demo_interval=0)
        def send(c,sid,h,values):
            t=perf_counter(); r=c.post('/ingest',json=dict(zip(['station_id','timestamp','temperature_c','pressure_hpa','humidity_pct'],[sid,(datetime(2025,6,15,12)+timedelta(hours=h)).isoformat(),*values])))
            latency.append((perf_counter()-t)*1000); assert r.status_code==200,r.text; return r.json()
        def alerts(c,sid): return c.get('/alerts',params={'station_id':sid}).json()
        def sql(query,*args):
            with sqlite3.connect(db) as con: return con.execute(query,args).fetchall()
        with TestClient(make()) as c:
            for i in range(170): send(c,'WINDOW',i,[None,None,None] if i<55 else [32+(i%5)*.3,1008+(i%7)*.2,65+(i%4)*.6])
            send(c,'REC',0,[32,1008,65]); peak=send(c,'REC',1,[55,1008,65]); assert peak['fault_type']=='Spike' and peak['shap_values'] and peak['corrected_value']
            assert len(alerts(c,'REC'))==1
            assert sql('SELECT temperature_c FROM readings WHERE station_id=? ORDER BY id','REC')==[(32.,),(55.,)]
            try:
                with sqlite3.connect(db) as con: con.execute('UPDATE readings SET temperature_c=32 WHERE station_id=?',('REC',))
            except sqlite3.IntegrityError: pass
            else: raise AssertionError('Raw update should fail')
            cal=(datetime.now(IST).date()-timedelta(days=78)).isoformat(); assert c.post('/stations/REC/calibration',json={'calibrated_on':cal}).json()['days_since_calibration']==78
            before=c.get('/alerts').json(); assert len(before)==50
            health=c.get('/stations/WINDOW/health').json(); assert health['samples_in_window']==168
        with TestClient(make()) as c:
            assert c.get('/alerts').json()==before and c.get('/stations/WINDOW/health').json()==health
            assert c.get('/stations/REC/health').json()['days_since_calibration']==78
            recovered=send(c,'REC',2,[32,1008,65]); assert not recovered['is_anomaly'] and recovered['recovery_suppressed'] and recovered['recovery_of']==peak['anomaly_id'],recovered
            assert len(alerts(c,'REC'))==1
            assert send(c,'REC',3,[55,1008,65])['is_anomaly']; assert not send(c,'REC',4,[32,1008,65])['is_anomaly']; assert len(alerts(c,'REC'))==2
            send(c,'MULTI',0,[32,1008,65]); send(c,'MULTI',1,[55,1008,65]); assert send(c,'MULTI',2,[32,970,65])['is_anomaly']
            send(c,'SIMPLE',0,[32,1008,65]); send(c,'SIMPLE',1,[55,1008,65]); assert not send(c,'SIMPLE',2,[32,1008,65])['is_anomaly']; assert len(alerts(c,'SIMPLE'))==1
            assert sql('SELECT count(*) FROM explanations')==sql('SELECT count(*) FROM alerts')
            assert sql('SELECT count(*) FROM readings WHERE station_id=?','WINDOW')==[(170,)]
            assert sql('SELECT count(*) FROM sensor_health WHERE station_id=?','WINDOW')==[(170,)]
            assert c.post('/ingest',json={'station_id':'REC','timestamp':'2025-06-15T16:00:00','temperature_c':32,'pressure_hpa':1008,'humidity_pct':65}).status_code==409
        report['restart']={'restored_alerts':50,'restored_health_samples':168,'calibration_preserved':True,'raw_immutable':True,'duplicate_rejected':True}
        report['spike']={'simple_alerts':1,'recovery_after_restart':True,'distinct_spike_detected':True,'other_sensor_fault_preserved':True}
        db=Path(tmp)/'watchdog.db'
        def wait_alert(c,sid,count):
            deadline=monotonic()+7
            while monotonic()<deadline:
                found=[x for x in alerts(c,sid) if x['source']=='watchdog']
                if len(found)>=count:return found[0]
                sleep(.08)
            raise AssertionError('Watchdog did not fire')
        with TestClient(make(.6)) as c:
            send(c,'WATCH',0,[32,1008,65]); start=monotonic()
            demo=c.post('/demo/start',json={'scenario':'baseline'}).json()['station_id']; c.post(f'/demo/{demo}/step')
            timeout=wait_alert(c,'WATCH',1); elapsed=monotonic()-start
            assert elapsed>=1.65 and timeout['fault_type']=='Dropout' and timeout['shap_values']=={'communication_timeout':100.}
            assert c.get('/stations/WATCH/health').json()['communication_status']=='offline'
            assert sql('SELECT count(*) FROM readings WHERE station_id=?','WATCH')==[(1,)]
            assert sql('SELECT reading_id FROM alerts WHERE anomaly_id=?',timeout['anomaly_id'])==[(None,)]
            sleep(2); assert len(alerts(c,'WATCH'))==1 and not alerts(c,demo)
        with TestClient(make(.6)) as c:
            sleep(.4); assert len(alerts(c,'WATCH'))==1
            assert c.get('/stations/WATCH/health').json()['communication_status']=='offline'
            send(c,'WATCH',1,[32.1,1008.2,65.1]); assert c.get('/stations/WATCH/health').json()['communication_status']=='online'
            wait_alert(c,'WATCH',2); assert len(alerts(c,'WATCH'))==2 and not alerts(c,demo)
        report['watchdog']={'expected_interval_seconds':.6,'timeout_threshold_seconds':1.8,'observed_seconds_after_response':round(elapsed,3),'one_alert_per_outage':True,'latch_restored':True,'rearmed_after_packet':True,'demo_exempt':True,'no_fabricated_readings':True}
        report['roundtrip_latency_ms']={'count':len(latency),'mean':round(float(np.mean(latency)),3),'p95':round(float(np.percentile(latency,95)),3),'max':round(max(latency),3),'under_100ms':sum(x<100 for x in latency)}; report['passed']=True
    (ROOT/'backend/reliability_results.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__':run()
