"""One-second ego-motion evaluation on labeled KITTI odometry drives.

Run with Python 3.10+ and NumPy: python evaluate.py
Downloads the two small official archives unless supplied via --data-dir.
Saves per-window results in SQLite only if --database is specified.
Dataset: https://www.cvlibs.net/datasets/kitti/eval_odometry.php
Geiger, Lenz & Urtasun, Are we ready for Autonomous Driving? The KITTI
Vision Benchmark Suite, CVPR 2012. This is a custom forecasting experiment.
"""

import argparse
import hashlib
import io
import sqlite3
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ARCHIVES = {
    "poses": "a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1",
    "calib": "fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075",
}
BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"
LOOKBACKS = (0.2, 0.5, 1.0)


def archive(data_dir, key):
    name = f"data_odometry_{key}.zip"
    path = data_dir / name
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(BASE_URL + name, timeout=45) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != ARCHIVES[key]:
        raise ValueError(f"Unexpected archive contents for {name}")
    if not path.exists():
        path.write_bytes(payload)
    return ZipFile(io.BytesIO(payload))


def drive_windows(poses, timing, drive):
    times = np.loadtxt(timing.open(f"dataset/sequences/{drive:02}/times.txt"))
    matrices = np.loadtxt(poses.open(f"dataset/poses/{drive:02}.txt")).reshape(-1, 3, 4)
    assert len(times) == len(matrices) and np.all(np.diff(times) > 0)
    assert np.isfinite(matrices).all() and np.isfinite(times).all()
    # Project onto the initial camera's XZ plane, using the current heading.
    positions = matrices[:, (0, 2), 3]
    yaw = np.unwrap(np.arctan2(matrices[:, 0, 2], matrices[:, 2, 2]))
    rows = np.flatnonzero((times >= times[0] + 1) & (times <= times[-1] - 1))
    now = times[rows]
    forward = np.column_stack((np.sin(yaw[rows]), np.cos(yaw[rows])))
    right = np.column_stack((forward[:, 1], -forward[:, 0]))
    axes = np.stack((forward, right), axis=1)

    def displacement(offset):
        points = np.column_stack([np.interp(now + offset, times, col) for col in positions.T])
        return np.einsum("nij,nj->ni", axes, points - positions[rows])

    # All input windows end at the anchor. Future points are labels only.
    velocity = {lag: -displacement(-lag) / lag for lag in LOOKBACKS}
    recent = velocity[0.5]
    previous = 2 * velocity[1.0] - recent
    acceleration = (recent - previous) / 0.5
    heading_change = yaw[rows] - np.interp(now - 1, times, yaw)
    yaw_rate = (yaw[rows] - np.interp(now - 0.5, times, yaw)) / 0.5
    speed = np.linalg.norm(recent, axis=1)
    speed_change = (speed - np.linalg.norm(previous, axis=1)) / 0.5
    scenario = np.select(
        [speed < 1, np.abs(heading_change) >= np.deg2rad(5), speed_change <= -1, speed_change >= 1],
        ["Low speed", "Turning", "Slowing", "Accelerating"], default="Steady"
    )
    x = np.column_stack([
        *velocity.values(), acceleration, speed_change, heading_change, yaw_rate,
        speed * yaw_rate, speed * yaw_rate**2, speed * heading_change,
    ])
    return {
        "drive": np.full(len(rows), drive), "frame": rows, "time": now,
        "scenario": scenario, "features": x, "target": displacement(1.0),
        "baseline": np.stack(list(velocity.values()), axis=1), "pose_count": len(times),
    }


def fit_ridge(x, y, penalty):
    """Fit a two-output ridge correction in metres, with an unpenalized intercept."""
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = (x - center) / scale
    bias = y.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - bias))
    return lambda given: ((given - center) / scale) @ coef + bias


def distance(vectors):
    return np.linalg.norm(vectors, axis=1)


def evaluate(data_dir, database=":memory:"):
    with archive(data_dir, "poses") as poses, archive(data_dir, "calib") as times:
        samples = [drive_windows(poses, times, drive) for drive in range(11)]
    counts = [s["pose_count"] for s in samples]
    data = {key: np.concatenate([s[key] for s in samples])
            for key in samples[0] if key != "pose_count"}
    train = data["drive"] < 7
    valid = data["drive"] == 7
    test = data["drive"] >= 8
    assert np.all(train.astype(int) + valid + test == 1)
    x, y = data["features"], data["target"]
    # Pick both the baseline and regularization using the validation drive alone.
    validation_errors = [
        distance(y[valid] - data["baseline"][valid, i]).mean() for i in range(len(LOOKBACKS))
    ]
    best = int(np.argmin(validation_errors))
    base = data["baseline"][:, best]
    residual = y - base
    candidates = {}
    for penalty in (0.01, 0.1, 1, 10, 100, 1000):
        predict = fit_ridge(x[train], residual[train], penalty)
        candidates[penalty] = distance(residual[valid] - predict(x[valid])).mean()
    chosen = min(candidates, key=candidates.get)
    fit = fit_ridge(x[train], residual[train], chosen)
    model = base[test] + fit(x[test])
    baseline_error = distance(y[test] - base[test])
    model_error = distance(y[test] - model)
    assert np.isfinite(model_error).all()
    db = sqlite3.connect(database)
    with db:
        db.execute("""CREATE TABLE kitti_results (
            drive INTEGER, frame INTEGER, seconds REAL, scenario TEXT,
            baseline_m REAL, model_m REAL, actual_displacement_m REAL,
            PRIMARY KEY(drive, frame))""")
        db.executemany("INSERT INTO kitti_results VALUES (?, ?, ?, ?, ?, ?, ?)", zip(
            data["drive"][test].tolist(), data["frame"][test].tolist(),
            data["time"][test].tolist(), data["scenario"][test].tolist(),
            baseline_error.tolist(), model_error.tolist(), distance(y[test]).tolist(), strict=True))
    summaries = {}
    for label, expression in [("overall", "'All drives'"), ("drive", "printf('%02d',drive)"),
                              ("scenario", "scenario")]:
        # The 95th percentile uses the nearest-rank convention.
        result = db.execute(f"""
          WITH ranked AS (
            SELECT {expression} AS cohort, baseline_m, model_m,
                   ROW_NUMBER() OVER (PARTITION BY {expression} ORDER BY baseline_m) AS b_rank,
                   ROW_NUMBER() OVER (PARTITION BY {expression} ORDER BY model_m) AS m_rank,
                   COUNT(*) OVER (PARTITION BY {expression}) AS n
            FROM kitti_results
          )
          SELECT cohort, COUNT(*), AVG(baseline_m), AVG(model_m),
                 MIN(CASE WHEN b_rank * 100 >= n * 95 THEN baseline_m END),
                 MIN(CASE WHEN m_rank * 100 >= n * 95 THEN model_m END),
                 SUM(baseline_m > 1.0), SUM(model_m > 1.0)
          FROM ranked GROUP BY cohort ORDER BY cohort
        """).fetchall()
        summaries[label] = result
        assert sum(r[1] for r in result) == int(test.sum())
    # Keep one anchor every 20 frames as a sensitivity check on overlapping windows.
    spaced = db.execute("""
        SELECT COUNT(*), AVG(baseline_m), AVG(model_m)
        FROM kitti_results WHERE frame % 20 = 10
    """).fetchone()
    # Inspect paired misses after evaluation. Future displacement is a diagnostic
    # outcome only. Neither the features nor the scenario rules depend on it.
    misses = db.execute("""
        SELECT drive, frame, seconds, baseline_m, model_m, actual_displacement_m
        FROM kitti_results
        WHERE scenario = 'Low speed' AND (baseline_m > 1 OR model_m > 1)
        ORDER BY drive, frame
    """).fetchall()
    db.close()
    assert np.isclose(summaries["overall"][0][3], np.mean(model_error))
    return dict(poses=sum(counts), train=int(train.sum()), validation=int(valid.sum()),
                test=int(test.sum()), lookback=LOOKBACKS[best], penalty=chosen,
                summaries=summaries, spaced=spaced, low_speed_misses=misses,
                validation_errors=validation_errors, candidates=candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("kitti-input"))
    parser.add_argument("--database", default=":memory:", help="Optional new SQLite results file")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    results = evaluate(args.data_dir, args.database)
    print("KITTI poses:", results["poses"], "Train, validation, test windows:",
          results["train"], results["validation"], results["test"])
    print("Baseline lookback (s):", results["lookback"], "Ridge penalty:", results["penalty"])
    print("Cohort             n    Mean (m) CV / Ridge    P95 (m) CV / Ridge    > 1 m CV / Ridge")
    for table in results["summaries"].values():
        for name, n, b, m, bp, mp, bc, mc in table:
            print(f"{name:14s} {n:5d}     {b:.4f} / {m:.4f}        {bp:.4f} / {mp:.4f}         {bc} / {mc}")
    size, base, model = results["spaced"]
    print(f"Every 20th frame: {size} windows, {base:.4f} m vs {model:.4f} m ({1-model/base:.1%} lower)")
    print("Low-speed misses > 1 m: drive, frame, time (s), CV error, ridge error, actual displacement (m)")
    for d, f, t, b, m, a in results["low_speed_misses"]:
        print(f"{d:02d} {f:5d} {t:8.3f} {b:.3f} {m:.3f} {a:.3f}")
