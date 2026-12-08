"""Offline API-to-Plotly integration tests. No fabricated UI results."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from backend.main import create_app
from dashboard.charts import SENSORS, reading_chart, gauge, drift_chart, alert_rows

ROOT=Path(__file__).resolve().parents[1]
FIX=ROOT/'demo_fixture'


def run():
    report={}
    temp = TemporaryDirectory()
    app=create_app(FIX/'skyguard_model.pkl',FIX/'kolkata_aws_injected.csv',demo_interval=0,db_path=Path(temp.name)/'test.db')
    with TestClient(app) as client:
        def req(method,url,**kwargs):
            r=client.request(method,url,**kwargs); assert r.status_code==200,r.text; return r.json()
        previous=[]
        for scenario,expected in [('baseline','Normal'),('spike','Spike'),('frozen','Frozen'),('heatwave','Genuine Event'),('baseline','Normal')]:
            session=req('POST','/demo/start',json={'scenario':scenario}); sid=session['station_id']
            assert sid not in previous; previous.append(sid)
            assert req('GET',f'/stations/{sid}/readings')==[]
            count=0
            for i in range(min(session['total'],12 if scenario=='baseline' else 36)):
                step=req('POST',f'/demo/{sid}/step'); assert step['reading']['station_id']==sid; count+=1
            rows=req('GET',f'/stations/{sid}/readings'); assert len(rows)==count
            assert all(x['timestamp']<y['timestamp'] for x,y in zip(rows,rows[1:]))
            assert any(r['fault_type']==expected for r in rows),(scenario,[r['fault_type'] for r in rows])
            alerts=req('GET','/alerts',params={'station_id':sid}); assert all(r['station_id']==sid for r in alerts)
            health=req('GET',f'/stations/{sid}/health'); assert 0<=health['health_score']<=100
            for key in SENSORS:
                fig=reading_chart(rows,key); fig.to_json(); drift_chart(health['residual_history'],key).to_json()
            gauge(health['health_score']).to_json(); gauge(None).to_json(); alert_rows(alerts)
            if scenario=='heatwave':
                assert not any(r['is_anomaly'] for r in rows),alerts
                assert any(t.name=='Genuine Event - Passed' for t in reading_chart(rows,'temperature_c').data)
            if scenario in ('spike','frozen'):
                assert any(t.name=='Sensor fault' for key in SENSORS for t in reading_chart(rows,key).data)
                assert alert_rows(alerts)[0]['Explanation']
            report[scenario]={'readings':len(rows),'alerts':len(alerts),'genuine_passes':sum(r['fault_type']=='Genuine Event' for r in rows),'expected_classification':expected}
        for i,vals in enumerate([[32,1008,65],[None,None,None]]):
            req('POST','/ingest',json={'station_id':'LIVE-001','timestamp':f'2025-06-15T{12+i}:00:00',**dict(zip(SENSORS,vals))})
        assert req('GET','/stations')==['LIVE-001']
        live=req('GET','/stations/LIVE-001/readings'); assert live[-1]['fault_type']=='Dropout'
        for key in SENSORS:
            fig=reading_chart(live,key); assert fig.data[0].y[-1] is None; fig.to_json()
        report['live_station']={'readings':len(live),'dropout_preserved_as_gap':True}
        from backend.demo import step_demo
        session=req('POST','/demo/start',json={'scenario':'baseline'}); sid=session['station_id']
        e=app.state.engine; assert step_demo(e,sid,interval=2)['reading']
        assert step_demo(e,sid,interval=2)['reading'] is None
        report['two_second_rate_limit']=True
    report['passed']=True
    (ROOT/'dashboard/test_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__': run()
