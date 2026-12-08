"""SkyGuard AI: causal, hourly hybrid detector. Only trusted model files may be loaded."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from statsmodels.tsa.seasonal import STL
import joblib

SENSORS = ['temperature_c', 'pressure_hpa', 'humidity_pct']
FEATURES = SENSORS + ['hour_of_day', 'residual_temp', 'residual_pressure', 'residual_humidity']
WEIGHTS = np.array([.35, .35, .20, .10])
LOW = np.array([-50., 850., 0.]); HIGH = np.array([60., 1080., 100.])
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'skyguard_model.pkl'

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7,16), nn.ReLU(), nn.Linear(16,8),
                                 nn.ReLU(), nn.Linear(8,16), nn.ReLU(), nn.Linear(16,7))
    def forward(self, x):
        return self.net(x)

def timeline(frame, fill_gaps=True):
    df = frame[['timestamp', *SENSORS]].copy()
    df['timestamp'] = pd.to_datetime(df.timestamp, errors='raise')
    if df.empty or df.timestamp.duplicated().any() or not df.timestamp.is_monotonic_increasing:
        raise ValueError('Expected nonempty, sorted, unique timestamps')
    if df.timestamp.dt.tz is not None:
        raise ValueError('Use timezone-naive local IST timestamps consistently with Phase 1')
    if not df.timestamp.eq(df.timestamp.dt.floor('h')).all():
        raise ValueError('Trained ensemble expects hourly observations; minute data needs separate calibration')
    df[SENSORS] = df[SENSORS].apply(pd.to_numeric, errors='raise').astype(float)
    if fill_gaps:
        df = df.set_index('timestamp').reindex(pd.date_range(df.timestamp.iloc[0], df.timestamp.iloc[-1], freq='h', name='timestamp')).reset_index()
    return df.reset_index(drop=True)

def calendar_day(ts):
    # Map leap years to a 365-day calendar; Feb 29 shares Feb 28 baseline.
    return (ts.dt.dayofyear - 1 - (ts.dt.is_leap_year & (ts.dt.month > 2)).astype(int)
            - ((ts.dt.month == 2) & (ts.dt.day == 29)).astype(int)).to_numpy()

def fit_baseline(df):
    days, hours = calendar_day(df.timestamp), df.timestamp.dt.hour.to_numpy()
    baseline = np.empty((365,24,3))
    for j, sensor in enumerate(SENSORS):
        # Decompose training history only; smooth the extracted seasonal/trend components
        # into a calendar lookup. No centered STL is applied to inference data.
        fit = STL(df[sensor].to_numpy(), period=24, seasonal=13, robust=True).fit()
        for d in range(365):
            distance = np.abs(days-d); near = np.minimum(distance,365-distance) <= 15
            trend = np.median(fit.trend[near])
            for h in range(24):
                baseline[d,h,j] = trend + np.median(fit.seasonal[near & (hours==h)])
    return baseline

def features(df, baseline):
    x = df[SENSORS].to_numpy(); hour = df.timestamp.dt.hour.to_numpy()
    expected = baseline[calendar_day(df.timestamp),hour]
    residual = x - expected
    return np.column_stack([x,hour,residual]), expected, residual

def dew_point(t, rh):
    """Magnus approximation; RH=0 has no finite dew point, not an impossible reading."""
    t, rh = np.asarray(t,dtype=float), np.asarray(rh,dtype=float)
    with np.errstate(divide='ignore',invalid='ignore'):
        g = np.log(np.where(rh>0,rh/100,np.nan)) + 17.67*t/(243.5+t)
        return 243.5*g/(17.67-g)

def rate_warning(previous, current, elapsed_minutes):
    """Fast-path warning for a real 10-minute interval (not hourly extrapolation)."""
    return bool(0 < elapsed_minutes <= 10 and np.isfinite([previous,current]).all() and abs(current-previous)>3*elapsed_minutes/10)

def fast_physics_check(previous, current, elapsed_minutes):
    """Independent fast path for true subhourly packets; values in sensor order.

    Flags are warning evidence, never proof that rapid weather change is impossible.
    """
    prev=np.asarray(previous,dtype=float); cur=np.asarray(current,dtype=float)
    if prev.shape!=(3,) or cur.shape!=(3,) or elapsed_minutes<=0:
        raise ValueError('Expected 3 measurements and positive elapsed minutes')
    missing=bool(np.isnan(cur).any())
    invalid=bool(not missing and not valid_mask(cur[None,:])[0])
    rapid=False; mismatch=False; impossible=False
    if not missing and not invalid:
        dew=float(dew_point(cur[0],cur[2])); impossible=bool(np.isfinite(dew) and dew>cur[0]+.1)
        if valid_mask(prev[None,:])[0]:
            rapid=rate_warning(prev[0],cur[0],elapsed_minutes)
            dt,dp,dh=cur-prev
            mismatch=bool(rapid and dt>0 and dh>=-1 and abs(dp)<2)
    return {'dropout':missing,'out_of_range':invalid,'rapid_temperature_change':rapid,
            'warming_humidity_mismatch':mismatch,'impossible_dew_point':impossible}

def scale_score(raw, limits):
    lo, mid, hi = limits
    return np.interp(raw,[lo,mid,hi],[0.,50.,100.],left=0.,right=100.)

def limits(raw):
    a,b,c = np.quantile(raw,[.5,.95,.999]); return [float(a),float(max(b,a+1e-9)),float(max(c,b+1e-9,a+2e-9))]

def valid_mask(x):
    return np.isfinite(x).all(axis=1) & ((x>=LOW)&(x<=HIGH)).all(axis=1)


# Policy v2 keeps the seven-feature ensemble and adds a clean-fitted conditional
# temperature reference. No inference feature uses event labels, injected offsets,
# clean validation readings, calendar event dates, or future measurements.
def context_features(f, expected, timestamps):
    hour = f[:, 3] * (2 * np.pi / 24)
    day = calendar_day(timestamps) * (2 * np.pi / 365)
    p, h = f[:, 5] / 5., f[:, 6] / 15.
    season = np.column_stack([np.sin(day), np.cos(day), np.sin(hour), np.cos(hour)])
    return np.column_stack([expected[:, 0] / 10., expected[:, 1] / 10.,
                            expected[:, 2] / 20., p, h, p*h, h*h, p*p,
                            season, p[:, None]*season, h[:, None]*season])


def reference_inputs(x, expected, timestamps):
    a = pd.DataFrame(x[:, 1:])
    cols = [expected, x[:, 1:], x[:, 1:] - expected[:, 1:]]
    for lag in (1, 3, 6, 12, 24):
        cols.append(a.diff(lag).to_numpy())
    for w in (6, 24):
        cols.append(a.rolling(w, min_periods=w).mean().to_numpy())
    hour = timestamps.dt.hour.to_numpy()*2*np.pi/24
    cols.append(np.column_stack([np.sin(hour), np.cos(hour)]))
    return np.column_stack(cols)


def drift_inputs(x, expected, timestamps, artifact):
    # Quantize to native resolution to avoid injected-number-format leakage.
    x = np.round(x / np.array([.1,.1,1.])) * np.array([.1,.1,1.])
    safe = np.where(valid_mask(x)[:,None], x, np.nan)
    dx = pd.DataFrame(safe).diff().abs().to_numpy()
    safe[(dx >= [12.,15.,32.]).any(axis=1)] = np.nan
    pred = artifact['drift_reference'].predict(reference_inputs(safe, expected, timestamps))
    c = pd.Series(safe[:,0] - pred)
    t = pd.Series(safe[:,0] - expected[:,0])
    d = pd.Series(dew_point(safe[:,0],safe[:,2])-dew_point(expected[:,0],expected[:,2]))
    cols = []
    for r in (c,t,d):
        for w in (12,24,48,72):
            med = r.rolling(w,min_periods=w*3//4).median()
            prev = r.shift(w).rolling(w,min_periods=w*3//4).median()
            cols.extend([med, med-prev, r.rolling(w,min_periods=w*3//4).std()])
    for w in (24,48,72):
        for r in (c,t,d):
            cols.append(r.diff(24).rolling(w,min_periods=w*3//4).median())
    return np.column_stack(cols)


def freeze_inputs(x, expected):
    safe = pd.DataFrame(np.where(valid_mask(x)[:,None], x, np.nan))
    cols=[]
    for w in (1,2,3,6,12):
        cols += [safe.diff(w).abs().to_numpy(), pd.DataFrame(expected).diff(w).abs().to_numpy()]
    cols += [safe.to_numpy()-expected, safe.rolling(6,min_periods=4).std().to_numpy()]
    return np.column_stack(cols)


def fit_fault_models(clean, artifact, seed):
    """Independent randomized fault augmentations of 2023 only. Scores are not calibrated probabilities."""
    x=clean[SENSORS].to_numpy(); ts=clean.timestamp
    _,expected,_=features(clean,artifact['baseline'])
    rng=np.random.default_rng(seed+103)
    artifact['drift_reference']=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=4,random_state=seed).fit(reference_inputs(x,expected,ts),x[:,0])
    drift_x=[drift_inputs(x,expected,ts,artifact)]; drift_y=[np.zeros(len(x),bool)]
    freeze_x=[[] for _ in SENSORS]; freeze_y=[[] for _ in SENSORS]
    for trial in range(10):
        xx=x.copy(); labels=np.zeros(len(x),bool)
        for lo in range(180,len(x)-400,420):
            start=int(lo+rng.integers(0,120)); duration=int(rng.integers(72,169))
            rate=rng.uniform(.25,1.25)*rng.choice([-1.,1.])
            xx[start:start+duration,0] += rate*np.arange(1,duration+1)/24
            labels[start:start+duration]=True
        drift_x.append(drift_inputs(xx,expected,ts,artifact)); drift_y.append(labels)
        xx=x.copy(); labels=np.zeros_like(xx,dtype=bool)
        for start in range(30,len(x)-15,19):
            start+=int(rng.integers(0,10)); j=int(rng.integers(0,3)); duration=int(rng.integers(1,5))
            xx[start:start+duration,j]=xx[start-1,j]; labels[start:start+duration,j]=True
        ff=freeze_inputs(xx,expected)
        for j in range(3):
            repeat=np.r_[False,xx[1:,j]==xx[:-1,j]]
            freeze_x[j].append(ff[repeat]); freeze_y[j].append(labels[repeat,j])
    artifact['drift_classifier']=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=12,min_samples_leaf=150,l2_regularization=8,random_state=seed).fit(np.concatenate(drift_x),np.concatenate(drift_y))
    artifact['freeze_classifiers']=[HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=10,min_samples_leaf=60,l2_regularization=8,random_state=seed+j).fit(np.concatenate(freeze_x[j]),np.concatenate(freeze_y[j])) for j in range(3)]


def temporal_evidence(x, expected, res, f, timestamps, valid, spike, dew, artifact):
    """Finite-memory evidence, with at most 144 hours of prior context.

    A conditional reference reduces common-mode seasonal bias; it is not a
    second ground-truth thermometer. Slow faults are inherently ambiguous.
    """
    n = len(x)
    safe = pd.DataFrame(np.where(valid[:, None], x, np.nan), columns=SENSORS)
    delta = safe.diff().to_numpy()
    freeze_scores = {}
    # Exact repeated reports are expected at sensor resolution; corroborate
    # with normal expected motion and actual cross-channel motion. Do not treat
    # RH=100% saturation alone as a stuck sensor.
    for elapsed in (1, 2):
        same = safe.eq(safe.shift(1))
        if elapsed == 2:
            same &= safe.eq(safe.shift(2))
        same = same.to_numpy()
        expected_motion = abs(pd.DataFrame(expected).diff(elapsed).to_numpy())
        actual_motion = abs(safe.diff(elapsed).to_numpy())
        context = expected_motion / np.array([1., 1., 5.])
        cross = actual_motion / np.array([2., 2., 8.])
        for j in range(3):
            context[:, j] = np.fmax(context[:, j], np.nan_to_num(np.max(np.delete(cross, j, axis=1), axis=1), nan=0.))
        # Constant saturation is natural; require actual variation away from
        # saturation in the other signals before treating it as evidence.
        same[:, 2] &= (x[:, 2] < 99.5) & (x[:, 2] > .5)
        freeze_scores[f'freeze_{elapsed}h'] = np.where(same & valid[:, None], np.nan_to_num(context, nan=0.), -np.inf)
    conditional = np.full(n, np.nan)
    usable = valid & ~spike
    if usable.any():
        context = context_features(f, expected, timestamps)
        model = artifact['context_model']
        conditional[usable] = res[usable, 0] - model.predict(context[usable])
    dew_res = np.where(usable, dew - dew_point(expected[:, 0], expected[:, 2]), np.nan)
    seasonal = np.where(usable, res[:, 0], np.nan)
    c, d, t = map(pd.Series, (conditional, dew_res, seasonal))
    drift_scores = {}
    for hours in (24, 48, 72):
        minimum = int(hours * .75)
        cm = c.rolling(hours, min_periods=minimum).median()
        dm = d.rolling(hours, min_periods=minimum).median()
        tm = t.rolling(hours, min_periods=minimum).median()
        older = c.shift(hours).rolling(hours, min_periods=minimum).median()
        # Persistent bias corroborated by inferred moisture. The sign test is
        # symmetric for positive and negative calibration drift.
        coherent = (cm * dm > 0) & (cm * c > 0)
        bias = np.minimum(cm.abs(), 2 * dm.abs())
        drift_scores[f'context_bias_{hours}h'] = np.where(coherent & usable, bias, np.nan)
        # Compare nonoverlapping recent and preceding windows. This helps
        # detect developing drift before the absolute residual grows large.
        change = cm - older
        trend = np.minimum(bias, 2 * change.abs())
        drift_scores[f'context_trend_{hours}h'] = np.where(coherent & (cm*change > 0) & usable, trend, np.nan)
        seasonal_bias = np.minimum(tm.abs(), 2 * dm.abs())
        drift_scores[f'seasonal_bias_{hours}h'] = np.where((tm*dm>0)&(tm*t>0)&usable, seasonal_bias, np.nan)
    if 'drift_classifier' in artifact:
        v = artifact['drift_classifier'].predict_proba(drift_inputs(x,expected,timestamps,artifact))[:,1]
        drift_scores['learned_drift'] = np.where(usable,v,np.nan)
        ff = freeze_inputs(x,expected)
        fp = np.column_stack([m.predict_proba(ff)[:,1] for m in artifact['freeze_classifiers']])
        repeat = safe.eq(safe.shift(1)).to_numpy()
        freeze_scores['learned_frozen'] = np.where(repeat & valid[:,None],fp,-np.inf)
    return freeze_scores, drift_scores


def policy_masks(e, policy):
    """The same exact decision masks are used by calibration and inference."""
    n = len(e['valid'])
    if policy['frozen_kind'] == 'legacy':
        frozen_mask = e['legacy_frozen_mask'].copy()
    elif policy['frozen_kind'] == 'off':
        frozen_mask = np.zeros((n, 3), bool)
    else:
        frozen_mask = e['freeze_scores'][policy['frozen_kind']] >= policy['frozen_threshold']
        # Always retain the stronger two-hour signature when selecting an early
        # warning threshold. Calibration evaluates the union, not just one row.
        if policy['frozen_kind'] == 'freeze_1h':
            frozen_mask |= e['freeze_scores']['freeze_2h'] >= policy['frozen_confirm_threshold']
    frozen = frozen_mask.any(axis=1) & e['valid']
    if policy['drift_kind'] == 'legacy':
        drift = e['legacy_drift'].copy()
    elif policy['drift_kind'] == 'off':
        drift = np.zeros(n, bool)
    else:
        drift = e['drift_scores'][policy['drift_kind']] >= policy['drift_threshold']
    # A coherent extreme-weather regime is not itself evidence of calibration
    # failure. Strong spike/frozen/bounds/missing rules remain independent.
    drift &= e['valid'] & ~e['weather_signature']
    guard = e['weather_signature'] & ~frozen & ~e['spike'] & ~drift
    if policy['generic_mode'] == 'off':
        generic = np.zeros(n, bool)
    else:
        forest = e['if_raw'] >= policy['if_cutoff']
        ae = e['ae_raw'] >= policy['ae_cutoff']
        gate = {'either': forest | ae, 'both': forest & ae, 'if': forest, 'ae': ae}[policy['generic_mode']]
        generic = (e['base'] >= policy['threshold']) & gate & e['valid'] & ~guard
        if policy['require_temporal']:
            generic &= e['temporal_warning']
    return frozen_mask, frozen, drift, guard, generic


def explain_temporal(details, prediction):
    """Keep the Phase 3 schema and SHAP values, but describe the new rule accurately."""
    if not bool(prediction['is_anomaly']):
        return details
    kind = prediction.get('temporal_rule', '')
    first_line = details['explanation'].split('\n', 1)[0]
    if kind == 'learned_frozen':
        line = 'Repeated sensor value and learned temporal evidence suggest a hold; naturally repeated readings remain possible.'
    elif kind == 'learned_drift':
        line = 'Temporal classifier trained on randomized calibration faults over historical weather detected a suspicious multiscale residual pattern; not a confirmed diagnosis.'
    elif kind == 'freeze_1h':
        line = 'Repeated sensor value with corroborating expected or cross-sensor movement; early stuck-sensor suspicion (not proof).'
    elif kind.startswith('context_'):
        line = 'Persistent conditional temperature residual and inferred moisture bias are consistent with suspected calibration drift; weather variation may also explain the signal.'
    elif kind.startswith('seasonal_bias_'):
        line = 'Persistent seasonal temperature and inferred moisture residuals are consistent with suspected calibration drift, not a confirmed hardware diagnosis.'
    else:
        return details
    return dict(details, explanation=first_line+'\n'+line)

class SkyGuardDetector:
    def __init__(self, artifact):
        self.artifact = artifact
        self.ae = Autoencoder()
        self.ae.load_state_dict({k:torch.as_tensor(v) for k,v in artifact['ae_state'].items()})
        self.ae.eval()
        self.history = None

    @classmethod
    def fit(cls, clean, epochs=35, seed=42):
        torch.set_num_threads(1); torch.manual_seed(seed)
        clean = timeline(clean)
        if len(clean)<8760 or clean.timestamp.dt.year.nunique()!=1 or len(np.unique(calendar_day(clean.timestamp)))!=365:
            raise ValueError('Fit needs one complete clean calendar year')
        if not valid_mask(clean[SENSORS].to_numpy()).all():
            raise ValueError('Training data must be finite and within operating bounds')
        baseline = fit_baseline(clean)
        f, expected, res = features(clean,baseline)
        scaler = StandardScaler().fit(f); z = scaler.transform(f).astype(np.float32)
        forest = IsolationForest(n_estimators=150, contamination='auto',random_state=seed,n_jobs=1).fit(z)
        ae = Autoencoder(); opt = torch.optim.Adam(ae.parameters(),lr=.001)
        data = torch.tensor(z); generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for idx in torch.randperm(len(data),generator=generator).split(256):
                batch=data[idx]; loss=(ae(batch)-batch).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        ae.eval()
        with torch.no_grad(): err=(ae(data)-data).square().mean(dim=1).numpy()
        med=np.median(res,axis=0); sigma=np.maximum(1.4826*np.median(abs(res-med),axis=0),[.25,.3,1.])
        stl=np.max(abs(res)/sigma,axis=1)
        # Learn distribution of persistent temperature residuals from clean training only.
        rolling=pd.Series(res[:,0]).rolling(72,min_periods=72).median().dropna().to_numpy()
        drift_limit=max(1.2,float(np.quantile(abs(rolling),.98)))
        dew_res=dew_point(clean.temperature_c,clean.humidity_pct)-dew_point(expected[:,0],expected[:,2])
        dew_roll=pd.Series(dew_res).rolling(72,min_periods=60).median().abs().dropna()
        dew_drift_limit=max(.65,float(dew_roll.quantile(.98)))
        context_model = Ridge(alpha=25.).fit(context_features(f, expected, clean.timestamp), res[:, 0])
        artifact={'version':3,'context_model':context_model,'baseline':baseline,'scaler':scaler,'forest':forest,
                    'ae_state':{k:v.detach().cpu().numpy() for k,v in ae.state_dict().items()},
                    'residual_scale':sigma,'limits':[limits(-forest.score_samples(z)),limits(err),limits(stl)],
                    'drift_limit':drift_limit,'dew_drift_limit':dew_drift_limit,'threshold':80.,'weights':WEIGHTS.copy(),'features':FEATURES.copy(),
                    'training_year':int(clean.timestamp.dt.year.iloc[0]),'data_source':'unspecified'}
        fit_fault_models(clean,artifact,seed)
        return cls(artifact)

    def save(self,path=MODEL_PATH):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); joblib.dump(self.artifact,path,compress=3)

    @classmethod
    def load(cls,path=MODEL_PATH):
        return cls(joblib.load(path))

    def predict_batch(self,frame, *, explain=True, _evidence=False):
        """Causal scoring: row t depends only on prefit artifacts and rows <= t."""
        df=timeline(frame); x=df[SENSORS].to_numpy(); n=len(df)
        f, expected, res=features(df,self.artifact['baseline']); valid=valid_mask(x)
        missing=np.isnan(x).any(axis=1); invalid=(~valid)&(~missing)
        clean_x=pd.DataFrame(np.where(valid[:,None],x,np.nan),columns=SENSORS)
        delta=clean_x.diff().to_numpy(); dt,dp,dh=delta.T
        dew=dew_point(clean_x.temperature_c,clean_x.humidity_pct)
        dd=pd.Series(dew).diff().to_numpy()
        # 0% RH has no finite dew point; invalid RH is caught before this calculation.
        dew_bad=(dew>x[:,0]+.1)|(np.isfinite(dd)&(abs(dd)>12))
        warm_mismatch=(dt>=5)&(dh>=-1)&(abs(dp)<2)
        physics=np.where(dew_bad,75.,0.)+np.where(warm_mismatch,50.,0.)
        physics=np.minimum(100.,physics)
        comps=np.zeros((n,4)); comps[:,3]=physics
        if_raw=np.full(n,np.nan); ae_raw=np.full(n,np.nan)
        if valid.any():
            z=self.artifact['scaler'].transform(f[valid]).astype(np.float32)
            with torch.no_grad():
                zz=torch.tensor(z); err=(self.ae(zz)-zz).square().mean(1).numpy()
            raw=[-self.artifact['forest'].score_samples(z),err,np.max(abs(res[valid])/self.artifact['residual_scale'],axis=1)]
            if_raw[valid]=raw[0]; ae_raw[valid]=raw[1]
            for j,v in enumerate(raw): comps[valid,j]=scale_score(v,self.artifact['limits'][j])
        base=comps@self.artifact['weights']
        # Rule evidence uses only prior/current observations. Strong hourly jumps are
        # distinct from the minute-level rate_warning helper.
        spike_strength=abs(delta)/[12.,15.,32.]
        spike=np.any(spike_strength>=1,axis=1)&valid
        # A two-hour hold requires 3 equal samples. Demand contextual change too.
        same=(clean_x.eq(clean_x.shift(1)) & clean_x.eq(clean_x.shift(2))).to_numpy()
        expected_move=np.vstack([np.full((2,3),np.nan),abs(expected[2:]-expected[:-2])]) if n>=2 else np.full((n,3),np.nan)
        other_move=(clean_x-clean_x.shift(2)).abs().to_numpy()
        context=(expected_move>=[1.,1.,5.])
        # Other sensors changing strongly supports (but does not prove) a hold.
        moves=other_move>=[2.,2.,8.]
        for j in range(3): context[:,j] |= np.any(np.delete(moves,j,axis=1),axis=1)
        frozen_mask=same&context; frozen=frozen_mask.any(axis=1)&valid
        # Avoid contaminating slow statistics with gross single-point faults.
        r=pd.Series(np.where(valid&~spike,res[:,0],np.nan))
        drift_med=r.rolling(72,min_periods=60).median(); older=r.shift(72).rolling(72,min_periods=60).median()
        dew_res=pd.Series(dew-dew_point(expected[:,0],expected[:,2]))
        dew_med=dew_res.rolling(72,min_periods=60).median()
        drift=(drift_med.abs()>=self.artifact['drift_limit']) & ((drift_med-older).abs()>=.7) & (drift_med*res[:,0]>0)
        # A temperature-only drift should also perturb inferred moisture. A heatwave
        # with preserved vapor pressure need not. This is probabilistic evidence.
        drift &= (dew_med.abs()>=self.artifact['dew_drift_limit']) & (dew_med*drift_med>0) & (dew_med.abs()>=.35*drift_med.abs())
        drift=drift.fillna(False).to_numpy()&valid
        # Heat guard uses present/past data only, no event dates or ground truth.
        temp=clean_x.temperature_c; humid=clean_x.humidity_pct; press=clean_x.pressure_hpa
        hot_hours=(temp>=39).rolling(72,min_periods=1).sum().to_numpy()
        warming=(temp-temp.shift(3)).to_numpy(); drying=(humid-humid.shift(3)).to_numpy(); pressure_trend=(press-press.shift(3)).to_numpy()
        coordinated=(warming>=2)&(drying<=-4)&(pressure_trend<=.5)&(abs(pd.Series(dew).diff(3).to_numpy())<=8)
        # Sustained hot regime: allow nighttime context and stable pressure rather than
        # requiring pressure to fall at every hour. Guard never overrides strong rules.
        signature=(hot_hours>=4)&((temp.rolling(24,min_periods=1).max()>=39).to_numpy())
        recent_coherent=pd.Series(coordinated).rolling(24,min_periods=1).max().astype(bool).to_numpy()
        weather_signature=valid & signature & recent_coherent & ~dew_bad & ~warm_mismatch
        guard=weather_signature & ~spike & ~frozen & ~drift
        temporal_rule=np.full(n,'',dtype=object)
        generic=(base>=self.artifact['threshold'])&valid&~guard
        policy=self.artifact.get('decision_policy')
        if _evidence or policy is not None:
            if 'context_model' not in self.artifact:
                raise ValueError('Retrain to create the v2 contextual reference')
            freeze_scores, drift_scores = temporal_evidence(x, expected, res, f, df.timestamp, valid, spike, dew, self.artifact)
            evidence={'valid':valid,'missing':missing,'invalid':invalid,'spike':spike,
                      'base':base,'if_raw':if_raw,'ae_raw':ae_raw,'weather_signature':weather_signature,
                      'legacy_drift':drift,'legacy_frozen_mask':frozen_mask,
                      'freeze_scores':freeze_scores,'drift_scores':drift_scores,
                      'temporal_warning':(physics>0)|np.any(spike_strength>=.45,axis=1)}
            if _evidence: return evidence
            frozen_mask,frozen,drift,guard,generic=policy_masks(evidence,policy)
            temporal_rule[drift]=policy['drift_kind']; temporal_rule[frozen]=policy['frozen_kind']
            temporal_rule[frozen & (policy['frozen_kind']=='freeze_1h') & (freeze_scores['freeze_2h'].max(axis=1)>=policy['frozen_confirm_threshold'])]='freeze_2h'
        score=base.copy(); root=np.full(n,'Normal',dtype=object); sensor=np.full(n,'',dtype=object)
        alert=generic.copy()
        root[alert]='Uncertain'; root[guard]='Genuine Event'
        # A generic ensemble alert is uncertain rather than fabricating a fault cause.
        for mask,label,minimum,which in [(drift,'Drift',78.,np.zeros(n,int)),(frozen,'Frozen',84.,frozen_mask.argmax(1)),(spike,'Spike',90.,np.nan_to_num(spike_strength,nan=-1.).argmax(1))]:
            score[mask]=np.maximum(score[mask],minimum); alert[mask]=True; root[mask]=label; sensor[mask]=np.array(SENSORS)[which[mask]]
        score[invalid]=100.; alert[invalid]=True; root[invalid]='Out-of-Range'
        bad=(~np.isfinite(x))|(x<LOW)|(x>HIGH)
        sensor[invalid]=[';'.join(np.array(SENSORS)[m]) for m in bad[invalid]]
        score[missing]=100.; alert[missing]=True; root[missing]='Dropout'; sensor[missing]=[';'.join(np.array(SENSORS)[m]) for m in np.isnan(x[missing])]
        score[guard]=np.minimum(score[guard],max(0.,self.artifact['threshold']-.01))
        severity=np.select([~alert,score>=95,score>=85,score>=70],['None','Critical','High','Medium'],default='Low')
        status=np.where(alert,'Sensor Fault / Review',np.where(guard,'Genuine Extreme - Passed','Normal'))
        status[root=='Uncertain']='Uncertain - Review'
        predictions = pd.DataFrame({'timestamp':df.timestamp,'is_anomaly':alert,'status':status,'root_cause':root,'sensor':sensor,'severity':severity,
                             'ensemble_score':base.round(3),'anomaly_score':score.round(3),'confidence_pct':np.where(alert,np.maximum(50.,score),np.where(guard,75.,100.-base)).round(3),
                             'confidence_is_calibrated':False,
                             'if_score':comps[:,0].round(3),'ae_score':comps[:,1].round(3),'stl_score':comps[:,2].round(3),'physics_score':physics.round(3),
                             'dew_point_c':dew,'heat_guard':guard,'expected_temperature_c':expected[:,0],'expected_pressure_hpa':expected[:,1],'expected_humidity_pct':expected[:,2]})

        if policy is not None:
            predictions['temporal_rule']=np.where(np.isin(root,['Drift','Frozen']),temporal_rule,'')
        if explain:
            from .explain import enrich_batch
            details = enrich_batch(self, df, predictions)
            if policy is not None:
                details = [explain_temporal(d, r) for d,r in zip(details,predictions.to_dict('records'))]
            predictions['explanation_details'] = details
            for field in ('anomaly_id', 'parameter', 'fault_type', 'confidence', 'explanation',
                          'shap_values', 'top_features', 'shap_scope', 'shap_base_value',
                          'shap_explained_score', 'shap_status', 'original_values',
                          'corrected_values', 'imputation', 'correction_status'):
                predictions[field] = pd.Series([d[field] for d in details], dtype=object)
        return predictions

    def update(self,timestamp,temperature_c,pressure_hpa,humidity_pct):
        """Single station hourly stream. Missing hours expanded; returns latest result.
        For absence before next packet use backend watchdog (future phase).
        """
        row=pd.DataFrame([[timestamp,temperature_c,pressure_hpa,humidity_pct]],columns=['timestamp',*SENSORS]); row=timeline(row)
        if self.history is not None and row.timestamp.iloc[0]<=self.history.timestamp.iloc[-1]:
            raise ValueError('Out-of-order/duplicate packet')
        if self.history is not None:
            self.history=pd.concat([self.history,row],ignore_index=True)
        else: self.history=row
        cutoff=row.timestamp.iloc[0]-pd.Timedelta(hours=168)
        self.history=timeline(self.history.loc[self.history.timestamp>=cutoff])
        predictions = self.predict_batch(self.history, explain=False)
        from .explain import enrich_batch
        details = enrich_batch(self, self.history, predictions, latest_only=True)[0]
        result = predictions.iloc[-1].to_dict()
        details = explain_temporal(details, result)
        result.update(details)
        result['explanation_details'] = details
        # Return standard Python primitives and no non-finite numbers for API integration.
        for key, value in result.items():
            if isinstance(value, np.generic): value = value.item()
            if isinstance(value, float) and not np.isfinite(value): value = None
            result[key] = value
        return result
