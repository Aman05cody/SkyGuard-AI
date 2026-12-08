"""Exact local SHAP, causal corrections and JSON-safe explanations for SkyGuard AI."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .detector import FEATURES, SENSORS, LOW, HIGH, scale_score, features, dew_point

NAMES = dict(zip(FEATURES, ['Temperature', 'Atmospheric pressure', 'Relative humidity',
                           'Hour of day', 'Temperature seasonal residual',
                           'Pressure seasonal residual', 'Humidity seasonal residual']))
UNITS = dict(zip(SENSORS, ['°C', 'hPa', '%']))
MAX_GOOD_AGE_HOURS = 24.0


def finite(value):
    """JSON numbers or None; preserve missing values as null."""
    return float(value) if np.isfinite(value) else None


def statistical_score(detector, matrix):
    """Explain the actual IF + AE + STL contribution, in ensemble score points.

    Physics and rule overrides depend on history and are NOT part of this callable.
    """
    matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
    art = detector.artifact
    z = art['scaler'].transform(matrix).astype(np.float32)
    with torch.inference_mode():
        t = torch.from_numpy(z)
        error = (detector.ae(t) - t).square().mean(1).numpy()
    raw = [-art['forest'].score_samples(z), error,
           np.max(np.abs(matrix[:, 4:7]) / art['residual_scale'], axis=1)]
    components = np.column_stack([scale_score(v, art['limits'][i]) for i, v in enumerate(raw)])
    return components @ art['weights'][:3]


def exact_shap(fn, observation, background, names, scope):
    """Exact interventional Shapley values using SHAP's ExactExplainer.

    Single reference = expected seasonal weather at this timestamp (or all-clear
    rule indicators). Feature dependence is not modeled; attribution is not cause.
    """
    import shap
    observation = np.asarray(observation, dtype=float).reshape(1, -1)
    background = np.asarray(background, dtype=float).reshape(1, -1)
    # Default tabular masker uses np.isclose; for pressure near 1000 hPa
    # that can erase small but real changes. Preserve exact feature equality.
    masker = shap.maskers.Independent(background)
    masker.invariants = lambda x: np.equal(x, masker.data)
    explainer = shap.Explainer(fn, masker, algorithm='exact', feature_names=list(names))
    result = explainer(observation, max_evals=2 ** len(names), silent=True)
    values = np.asarray(result.values[0], dtype=float)
    base = float(np.asarray(result.base_values).reshape(-1)[0])
    score = float(fn(observation)[0])
    if not np.isclose(base + values.sum(), score, atol=1e-3, rtol=1e-6):
        raise RuntimeError(f'SHAP additivity check failed: {base + values.sum()} vs {score}')
    total = float(np.abs(values).sum())
    order = np.argsort(-np.round(np.abs(values), 10), kind='stable')
    top = []
    for i in order[:2]:
        top.append({'feature': names[i], 'name': NAMES.get(names[i], names[i]),
                    'shap_value': float(values[i]),
                    'contribution_pct': float(100 * abs(values[i]) / total) if total > 1e-12 else 0.0,
                    'direction': 'raises' if values[i] > 1e-12 else 'lowers' if values[i] < -1e-12 else 'neutral'})
    return {'shap_values': {name: float(v) for name, v in zip(names, values)},
            'top_features': top, 'shap_scope': scope, 'shap_base_value': base,
            'shap_explained_score': score, 'shap_status': 'computed'}


def rule_shap(x, root):
    """For missing/invalid rows explain the exact hard-rule score of 100."""
    mask = np.isnan(x) if root == 'Dropout' else ((~np.isfinite(x)) | (x < LOW) | (x > HIGH))
    return exact_shap(lambda a: 100.0 * np.any(a > .5, axis=1).astype(float),
                      mask.astype(float), np.zeros(3), SENSORS,
                      'missing_packet_rule' if root == 'Dropout' else 'operating_bounds_rule')


def corrections(x, expected, timestamp, sensor_names, last_good):
    """Causal blend: seasonal expected + most recent accepted raw measurement.

    Weight on last good = exp(-elapsed_hours/6), discarded after 24 h.
    This is interpolation between two estimates, not interpolation using future data.
    Never use a previous imputation as a trusted measurement.
    """
    output = {}
    for j, sensor in enumerate(SENSORS):
        if sensor not in sensor_names:
            continue
        last = last_good.get(sensor)
        age = (timestamp - last[0]).total_seconds() / 3600 if last else None
        usable = last is not None and 0 < age <= MAX_GOOD_AGE_HOURS
        weight = math.exp(-age / 6.0) if usable else 0.0
        estimate = weight * last[1] + (1 - weight) * expected[j] if usable else expected[j]
        corrected = float(np.clip(estimate, LOW[j], HIGH[j]))
        output[sensor] = {'original': finite(x[j]), 'corrected': corrected,
                          'unit': UNITS[sensor], 'seasonal_expected': float(expected[j]),
                          'last_good_value': float(last[1]) if usable else None,
                          'last_good_timestamp': last[0].isoformat() if usable else None,
                          'last_good_weight': weight, 'method': 'causal_seasonal_blend' if usable else 'seasonal_only',
                          'is_estimate': True}
    return output


def evidence_line(root, affected, x, expected, previous, elapsed_hours, dew, guard):
    parameter = ', '.join(NAMES[s] for s in affected) or 'Weather readings'
    if root == 'Spike':
        if previous is not None and np.isfinite(previous).all() and np.isfinite(x).all():
            delta = x - previous
            j = SENSORS.index(affected[0]) if affected else int(np.argmax(np.abs(delta)))
            unit = ' percentage points' if j == 2 else ' ' + UNITS[SENSORS[j]]
            return (f'{NAMES[SENSORS[j]]} changed {delta[j]:+.2f}{unit} in {elapsed_hours:g} h; '
                    f'pressure changed {delta[1]:+.2f} hPa and humidity {delta[2]:+.2f} percentage points. '
                    'A strong hourly jump triggered the suspected spike rule.')
        return f'{parameter}: a strong hourly jump triggered the suspected spike rule.'
    if root == 'Frozen':
        return f'{parameter} repeated across three hourly samples (2 h elapsed) despite changing expected or other readings; suspected stuck sensor.'
    if root == 'Drift':
        return (f'{parameter} shows persistent seasonal-residual and dew-point bias; '
                f'current temperature residual is {x[0]-expected[0]:+.2f} °C. Suspected calibration drift.')
    if root == 'Dropout':
        return f'Missing measurements: {parameter}. The missing-data rule fired; communication loss is a possible cause, not a confirmed diagnosis.'
    if root == 'Out-of-Range':
        return f'{parameter} violated the configured operating bounds or was non-finite; the invalid-reading rule fired.'
    if guard:
        return ('Recent sustained heat and coordinated warming/drying with plausible moisture and pressure evolution passed the weather guard; '
                'no independent strong fault rule fired.')
    if root == 'Uncertain':
        return 'The ensemble threshold was exceeded without a confirmed fault signature; manual review is appropriate.'
    return 'No actionable fault signature or ensemble alert was detected.'


def describe(detector, result, x, feature_row, expected, previous, elapsed_hours, last_good):
    """Build the requested explanation schema, plus corrections and attribution metadata."""
    ts = pd.Timestamp(result['timestamp']); root = str(result['root_cause'])
    alert = bool(result['is_anomaly']); guard = bool(result['heat_guard'])
    affected = [s for s in str(result['sensor']).split(';') if s in SENSORS]
    attribution = {'shap_values': {}, 'top_features': [], 'shap_scope': None,
                   'shap_base_value': None, 'shap_explained_score': None,
                   'shap_status': 'not_requested_no_alert'}
    if alert:
        if root in ('Dropout', 'Out-of-Range'):
            attribution = rule_shap(x, root)
        else:
            reference = np.r_[expected, feature_row[3], np.zeros(3)]
            attribution = exact_shap(lambda a: statistical_score(detector, a),
                                     feature_row, reference, FEATURES, 'statistical_ensemble')
    top = attribution['top_features']
    if top:
        scope = 'hard-rule score' if root in ('Dropout', 'Out-of-Range') else 'statistical ensemble score'
        parts = [f"{v['name']} {('has no effect on' if v['direction'] == 'neutral' else v['direction'])} the score ({v['contribution_pct']:.1f}% of absolute SHAP attribution)" for v in top]
        line1 = f"SHAP ({scope}): " + '; '.join(parts) + '.'
    elif guard:
        line1 = 'Genuine Extreme - Passed: unusual weather accepted; fault SHAP not required.'
    else:
        line1 = 'Normal reading: no fault SHAP required.'
    line2 = evidence_line(root, affected, x, expected, previous, elapsed_hours,
                          result.get('dew_point_c'), guard)
    corrected = corrections(x, expected, ts, affected, last_good) if alert else {}
    original = {s: finite(x[j]) for j, s in enumerate(SENSORS)}
    suggested = {s: v['corrected'] for s, v in corrected.items()}
    return {'anomaly_id': f'SG-{ts:%Y%m%dT%H%M%S}' if alert else None,
            'timestamp': ts.isoformat(), 'parameter': affected[0] if len(affected)==1 else affected or None,
            'fault_type': root, 'confidence': float(result['confidence_pct']),
            'confidence_is_calibrated': bool(result['confidence_is_calibrated']),
            'severity': str(result['severity']), 'explanation': line1 + '\n' + line2,
            **attribution, 'original_values': original, 'corrected_values': suggested,
            'imputation': corrected, 'correction_status': 'suggested' if corrected else 'not_applied'}


def enrich_batch(detector, df, predictions, *, latest_only=False):
    """Walk causally, use raw accepted readings only. For live calls explain latest only."""
    f, expected, _ = features(df, detector.artifact['baseline'])
    x = df[SENSORS].to_numpy(dtype=float)
    last_good = {}; output = []
    for i, result in enumerate(predictions.to_dict('records')):
        ts = pd.Timestamp(result['timestamp'])
        if not latest_only or i == len(df)-1:
            previous = x[i-1] if i else None
            elapsed = (ts - pd.Timestamp(df.timestamp.iloc[i-1])).total_seconds()/3600 if i else None
            output.append(describe(detector, result, x[i], f[i], expected[i], previous, elapsed, last_good))
        # Conservative: don't trust any raw sensor on an alerted row; never feed corrections back.
        if not result['is_anomaly']:
            for j, sensor in enumerate(SENSORS):
                if np.isfinite(x[i,j]) and LOW[j] <= x[i,j] <= HIGH[j]:
                    last_good[sensor] = (ts, float(x[i,j]))
    return output


def get_explanation(detector, frame):
    """Return JSON-safe explanation for latest chronological row, without changing detector state."""
    from .detector import timeline
    df = timeline(frame)
    pred = detector.predict_batch(df, explain=False)
    return enrich_batch(detector, df, pred, latest_only=True)[0]


def main():
    from .detector import SkyGuardDetector, MODEL_PATH
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=MODEL_PATH)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('ml/reports/explanations.json'))
    p.add_argument('--all', action='store_true', help='Include normal rows as well as alerts and passed weather events')
    a = p.parse_args()
    detector = SkyGuardDetector.load(a.model)
    result = detector.predict_batch(pd.read_csv(a.input))
    if not a.all:
        result = result[result.is_anomaly | result.heat_guard]
    records = result['explanation_details'].tolist()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Saved {len(records)} explanations to {a.output}')


if __name__ == '__main__':
    main()
