"""Generate synthetic weather and exercise Phase 1 + 2 end to end."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .train import run
from .detector import SkyGuardDetector, rate_warning, dew_point, fast_physics_check
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'demo_fixture'; out.mkdir(exist_ok=True)
    ts=pd.date_range('2023-01-01','2025-12-31 23:00',freq='h'); rng=np.random.default_rng(17)
    day=ts.dayofyear.to_numpy(); hour=ts.hour.to_numpy(); seasonal=np.cos(2*np.pi*(day-135)/365.25); daily=np.cos(2*np.pi*(hour-14)/24)
    day_noise=np.repeat(rng.normal(0,.65,len(ts)//24),24)
    temp=27+5.3*seasonal+4.1*daily+day_noise+rng.normal(0,.22,len(ts))
    pressure=1007-5*seasonal-1.6*daily+1.3*np.sin(2*np.pi*np.arange(len(ts))/120)+rng.normal(0,.12,len(ts))
    vapor=23+5*seasonal+1.0*np.sin(2*np.pi*np.arange(len(ts))/168)
    rh=np.clip(100*vapor/(6.112*np.exp(17.67*temp/(temp+243.5))),7,99)
    clean=pd.DataFrame({'timestamp':ts,'temperature_c':temp.round(3),'pressure_hpa':pressure.round(3),'humidity_pct':rh.round(3)})
    clean.to_csv(out/'kolkata_aws.csv',index=False)
    sys.path.insert(0,str(ROOT/'data'))
    from inject_anomalies import inject_anomalies
    injected,_=inject_anomalies(out/'kolkata_aws.csv',out,synthetic=True)
    run(out/'kolkata_aws.csv',out/'kolkata_aws_injected.csv',out/'ground_truth.csv',out/'skyguard_model.pkl',out/'reports',source='SYNTHETIC_SMOKE_TEST_ONLY')
    model=SkyGuardDetector.load(out/'skyguard_model.pkl')
    window=injected.iloc[9000:9180]
    batch=model.predict_batch(window)
    prefix=model.predict_batch(window.iloc[:165]); pd.testing.assert_frame_equal(prefix,batch.iloc[:165].reset_index(drop=True))
    for i,row in enumerate(window.iloc[:5].itertuples(index=False)):
        result=model.update(row.timestamp,row.temperature_c,row.pressure_hpa,row.humidity_pct)
        assert result['root_cause']==batch.loc[i,'root_cause']
    assert rate_warning(30,34,10) and not rate_warning(30,34,60)
    assert abs(float(dew_point(30,100))-30)<.01
    assert fast_physics_check([30,1005,60],[34,1005,60],10)['warming_humidity_mismatch']
    hot=injected.loc[injected.timestamp.between('2024-05-01','2024-05-07 23:00')].copy()
    hot.loc[hot.index[80],'temperature_c']=150
    assert model.predict_batch(hot).iloc[80].root_cause=='Out-of-Range'
    print('Smoke tests passed: serialization, prefix causality, streaming, physics helpers.')
if __name__=='__main__': main()
