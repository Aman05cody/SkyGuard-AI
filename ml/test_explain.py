"""Integration checks using Phase 2's reproducible synthetic fixture, not real weather."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .detector import SkyGuardDetector, SENSORS, LOW, HIGH, timeline
from .train import labels_for, metrics
from .explain import get_explanation

ROOT = Path(__file__).resolve().parents[1]


def run(model_path, input_path, truth_path, output_dir):
    detector = SkyGuardDetector.load(model_path)
    data = timeline(pd.read_csv(input_path))
    truth = pd.read_csv(truth_path)
    raw = detector.predict_batch(data, explain=False)
    labeled = raw.merge(labels_for(data.timestamp, truth), on='timestamp', validate='one_to_one')
    examples = []
    for label, root in [('SPIKE','Spike'), ('FROZEN','Frozen'), ('SLOW_DRIFT','Drift'),
                        ('DROPOUT','Dropout'), ('HEATWAVE','Genuine Event'), ('OUT_OF_RANGE','Out-of-Range')]:
        idx = labeled.index[labeled.actual_type.eq(label) & labeled.root_cause.eq(root)]
        assert len(idx), f'No example detected: {label}'
        i = int(idx[0]); window = data.iloc[max(0,i-168):i+1]
        details = get_explanation(detector, window)
        assert details['fault_type'] == root
        # End-of-window batch and latest-only explanations must agree.
        recent = detector.predict_batch(window, explain=False)
        from .explain import enrich_batch
        assert details == enrich_batch(detector, timeline(window), recent, latest_only=True)[0]
        detector.history = timeline(window.iloc[:-1]) if len(window)>1 else None
        last = window.iloc[-1]
        live = detector.update(last.timestamp, *[last[s] for s in SENSORS])
        assert live['explanation_details'] == details
        json.dumps(live, allow_nan=False)
        if root == 'Genuine Event':
            assert not live['is_anomaly'] and not details['corrected_values'] and not details['shap_values']
        else:
            assert live['is_anomaly'] and len(details['top_features']) == 2
            assert np.isclose(sum(details['shap_values'].values()) + details['shap_base_value'], details['shap_explained_score'])
            assert details['corrected_values']
            for s, value in details['corrected_values'].items():
                j=SENSORS.index(s); assert LOW[j] <= value <= HIGH[j]
                rec=details['imputation'][s]
                if rec['last_good_timestamp'] is not None:
                    assert pd.Timestamp(rec['last_good_timestamp']) < pd.Timestamp(details['timestamp'])
                    assert np.isclose(value, np.clip(rec['last_good_weight']*rec['last_good_value']+(1-rec['last_good_weight'])*rec['seasonal_expected'],LOW[j],HIGH[j]))
            if root == 'Dropout': assert all(v is None for v in details['original_values'].values())
        print(root, details['timestamp'], details['explanation'], details['corrected_values'], sep=' | ', flush=True)
        examples.append(details)
    # A small batch with a spike exercises the public batch API and prefix causality.
    frame = pd.DataFrame([['2025-06-15 13:00',32,1008,65], ['2025-06-15 14:00',55,1008,65],
                          ['2025-06-15 15:00',32,1008,65]],columns=['timestamp',*SENSORS])
    copy = frame.copy(deep=True)
    result = detector.predict_batch(frame)
    pd.testing.assert_frame_equal(frame,copy)
    assert result.iloc[1].explanation_details == detector.predict_batch(frame.iloc[:2]).iloc[-1].explanation_details
    assert result.iloc[1].root_cause == 'Spike'
    pd.testing.assert_frame_equal(result[detector.predict_batch(frame,explain=False).columns],detector.predict_batch(frame,explain=False))
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'example_outputs.json').write_text(json.dumps(examples[:5],indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    report=metrics(labeled[labeled.timestamp.dt.year.ge(2024)])
    (out/'test_summary.json').write_text(json.dumps({'source':detector.artifact.get('data_source'),'checks':'passed','metrics':report},indent=2),encoding='utf-8')
    print('PASS: six roots, exact SHAP additivity, streaming/batch parity, no future correction, strict JSON, no raw data mutation.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'demo_fixture/skyguard_model.pkl')
    parser.add_argument('--input',type=Path,default=ROOT/'demo_fixture/kolkata_aws_injected.csv')
    parser.add_argument('--truth',type=Path,default=ROOT/'demo_fixture/ground_truth.csv')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'examples')
    a=parser.parse_args();run(a.model,a.input,a.truth,a.output_dir)
