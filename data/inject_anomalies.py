"""Generate reproducible sensor faults and event-level ground truth."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from download_data import DATA_DIR, validate_data

SEED = 42
SENSORS = ["temperature_c", "pressure_hpa", "humidity_pct"]
EXPECTED = {"SPIKE": 5, "FROZEN": 3, "SLOW_DRIFT": 2, "DROPOUT": 4,
            "OUT_OF_RANGE": 3, "HEATWAVE": 1}
HEAT_START = pd.Timestamp("2024-05-01")
HEAT_END = HEAT_START + pd.Timedelta(days=7)  # exclusive
GUARD = 24  # leave a clean day around each injected event


def saturation_pressure(t):
    """Saturation vapor pressure in hPa (Magnus approximation)."""
    return 6.112 * np.exp(17.67 * t / (t + 243.5))


def synthetic_heatwave(df):
    """Create valid-weather stress test; never claim these are historical values."""
    # Raise daily maxima on May 2–5; keep May 1 and May 6–7 as context.
    for day, target in zip(pd.date_range("2024-05-02", periods=4), [42., 43., 44., 43.]):
        mask = df.timestamp.dt.normalize().eq(day)
        t = df.loc[mask, "temperature_c"].to_numpy(copy=True)
        rh = df.loc[mask, "humidity_pct"].to_numpy(copy=True)
        # Smooth daytime bump, zero at midnight boundaries.
        peak = int(np.argmax(t))
        if peak in (0, 23) or t.max() > target:
            # Rescale daily range if the base series is already hotter or peaks at night.
            span = t.max() - t.min()
            if span <= 0 or t.min() >= target:
                raise ValueError("Cannot safely construct synthetic heatwave from this day")
            adjusted = t.min() + (t - t.min()) * (target - t.min()) / span
        else:
            hours = np.arange(24)
            phase = np.where(hours <= peak, hours / peak, (23-hours)/(23-peak))
            adjusted = t + (target - t.max()) * np.sin(np.pi * phase / 2)**2
        vapor = rh / 100 * saturation_pressure(t)
        df.loc[mask, "temperature_c"] = np.round(adjusted, 3)
        df.loc[mask, "humidity_pct"] = np.round(np.clip(100*vapor/saturation_pressure(adjusted), 0, 100), 3)


def verify_ground_truth(path=DATA_DIR / "ground_truth.csv"):
    truth = pd.read_csv(path)
    counts = truth.groupby("fault_type")["event_id"].nunique().to_dict()
    if counts != EXPECTED or len(truth) != sum(EXPECTED.values()) or not truth.event_id.is_unique:
        raise ValueError(f"Unexpected event counts: {counts}")
    if not truth.label.eq(np.where(truth.fault_type.eq("HEATWAVE"), "NORMAL", "ANOMALY")).all():
        raise ValueError("Incorrect class labels")
    print("\nVerified event counts:")
    for kind, count in EXPECTED.items():
        print(f"{kind:14s} {counts[kind]}")
    print(f"Faults: {sum(counts.values())-counts['HEATWAVE']}; valid weather: {counts['HEATWAVE']}")
    return counts


def inject_anomalies(clean_path=DATA_DIR / "kolkata_aws.csv", output_dir=DATA_DIR, synthetic=False):
    clean = validate_data(pd.read_csv(clean_path))
    df = clean.copy(deep=True)
    rng = np.random.default_rng(SEED)
    timestamps = df.timestamp
    reserved = np.zeros(len(df), dtype=bool)
    # Protect the historical hot season around the target week from injected faults.
    reserved[timestamps.between("2024-04-19", "2024-05-08", inclusive="left").to_numpy()] = True
    events = []

    def record(kind, start, length, sensor, details, source="synthetic_fault", label="ANOMALY"):
        end = start + length
        events.append({"event_id": f"EVT-{len(events)+1:03d}", "fault_type": kind,
                       "label": label, "sensor": sensor, "start_timestamp": timestamps.iloc[start],
                       "end_timestamp_exclusive": timestamps.iloc[end-1]+pd.Timedelta(hours=1),
                       "duration_hours": length, "source": source, "details": details})

    def choose(length, year, condition=lambda start: True):
        # Avoid overlap and split boundaries, and leave room for the preceding reading.
        positions = np.flatnonzero(timestamps.dt.year.eq(year).to_numpy())
        for start in rng.permutation(np.arange(positions[0]+GUARD+1, positions[-1]-length-GUARD+2)):
            start = int(start)
            if not reserved[start-GUARD:start+length+GUARD].any() and condition(start):
                reserved[start:start+length] = True
                return start
        raise RuntimeError(f"No suitable window in {year} for {length} hours")

    def values(start, length, sensor):
        return clean.loc[start:start+length-1, sensor].to_numpy()

    def replace(start, length, sensor, new_values):
        df.loc[start:start+length-1, sensor] = new_values

    # Spikes stay inside the operating bounds to separate them from impossible values.
    bounds = {"temperature_c": (-50, 60), "pressure_hpa": (850, 1080), "humidity_pct": (0, 100)}
    spikes = [("temperature_c", 23.), ("pressure_hpa", -35.), ("humidity_pct", -40.),
              ("temperature_c", -20.), ("pressure_hpa", 30.)]
    for i, (sensor, delta) in enumerate(spikes):
        low, high = bounds[sensor]
        start = choose(1, 2024+i%2, lambda s: low <= values(s,1,sensor)[0]+delta <= high)
        replace(start, 1, sensor, values(start,1,sensor)+delta)
        record("SPIKE", start, 1, sensor, f"One reading shifted by {delta:+g}")

    # Hold the immediately preceding value for two subsequent hourly readings.
    for i, sensor in enumerate(SENSORS):
        start = choose(2, 2024+i%2, lambda s: np.all(values(s,2,sensor) != clean.at[s-1,sensor]))
        replace(start, 2, sensor, clean.at[start-1,sensor])
        record("FROZEN", start, 2, sensor, "Previous reading held for 2 hours")

    # Exactly 168 affected readings; +0.5 C/day and -0.5 C/day, respectively.
    for year, direction in [(2024, 1), (2025, -1)]:
        start = choose(168, year)
        offset = direction*0.5*np.arange(1,169)/24
        replace(start, 168, "temperature_c", values(start,168,"temperature_c")+offset)
        record("SLOW_DRIFT", start, 168, "temperature_c", f"{direction*0.5:+g} C/day for 7 days")

    # Keep timestamps: all three missing values represent an absent packet.
    for i, length in enumerate([1, 2, 4, 6]):
        start = choose(length, 2024+i%2)
        df.loc[start:start+length-1, SENSORS] = np.nan
        record("DROPOUT", start, length, "ALL", "All three readings missing")

    for i, (sensor, invalid) in enumerate(zip(SENSORS, [150., -10., 130.])):
        start = choose(1, 2024+i%2)
        replace(start, 1, sensor, invalid)
        record("OUT_OF_RANGE", start, 1, sensor, f"Invalid reading: {invalid:g}")

    if synthetic:
        synthetic_heatwave(df)
    heat_mask = timestamps.ge(HEAT_START) & timestamps.lt(HEAT_END)
    heat_start = int(np.flatnonzero(heat_mask.to_numpy())[0])
    record("HEATWAVE", heat_start, 168, "ALL",
           "Synthetic daily maxima 42,43,44,43 C on May 2-5" if synthetic else
           "Unmodified historical heatwave-period context, May 1-7; not all days necessarily extreme",
           "synthetic_weather" if synthetic else "historical_reanalysis", "NORMAL")
    truth = pd.DataFrame(events).sort_values("start_timestamp")
    # Validate interval labels and the actual mutations, not just the event counts.
    occupied = np.zeros(len(df), dtype=bool)
    for event in truth.itertuples(index=False):
        mask = (timestamps.ge(event.start_timestamp) & timestamps.lt(event.end_timestamp_exclusive)).to_numpy()
        if occupied[mask].any() or mask.sum() != event.duration_hours:
            raise ValueError("Overlapping or invalid event interval")
        occupied |= mask
        if event.label == "ANOMALY":
            cols = SENSORS if event.sensor == "ALL" else [event.sensor]
            if event.fault_type == "DROPOUT":
                if not df.loc[mask, cols].isna().all().all():
                    raise ValueError("Dropout contains nonmissing values")
            elif not (df.loc[mask, cols].to_numpy() != clean.loc[mask, cols].to_numpy()).all():
                raise ValueError("Fault did not change every labelled sensor reading")
    pd.testing.assert_frame_equal(df.loc[~occupied], clean.loc[~occupied])
    if not synthetic:
        pd.testing.assert_frame_equal(df.loc[heat_mask], clean.loc[heat_mask])
    else:
        peaks = df.loc[heat_mask].groupby(df.timestamp.dt.normalize()).temperature_c.max()
        np.testing.assert_allclose(peaks.iloc[1:5], [42,43,44,43])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "kolkata_aws_injected.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    truth.to_csv(output_dir / "ground_truth.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    verify_ground_truth(output_dir / "ground_truth.csv")
    peaks = df.loc[heat_mask].groupby(df.timestamp.dt.date).temperature_c.max()
    print("\nMay 1-7 daily temperature maxima (C):\n", peaks.to_string())
    print(f"Saved {len(df):,} rows and {len(truth)} events to {output_dir}")
    return df, truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-heatwave", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or (DATA_DIR / "synthetic_demo" if args.synthetic_heatwave else DATA_DIR)
    inject_anomalies(output_dir=output, synthetic=args.synthetic_heatwave)
