# Vehicle trajectory evaluation on KITTI

How accurately can a car's last second of motion predict where it will be a second later?

A ridge regression correction reduced mean position error from **0.642 m to 0.283 m** across 6,803 forecast windows on three held-out drives. The biggest improvement came on turns. At low speeds, both models missed by more than a meter six times, but they failed at different moments.

[One-page evaluation report](Vehicle_Trajectory_Evaluation.pdf) · [Evaluation code](evaluate.py) · [Tests](test_evaluate.py)

## Results by driving scenario

The baseline projects the car's recent velocity one second forward. The corrected model learns the difference between that forecast and the recorded displacement. Errors are planar distances in meters. Lower is better.

| Scenario | Windows | Mean error, constant velocity | Mean error, ridge | Misses over 1 m, baseline → ridge |
| :--- | ---: | ---: | ---: | ---: |
| Turning | 2,027 | 1.057 | 0.324 | 1,059 → 25 |
| Slowing | 586 | 1.039 | 0.410 | 312 → 8 |
| Accelerating | 426 | 0.670 | 0.279 | 50 → 3 |
| Steady | 3,666 | 0.356 | 0.241 | 147 → 17 |
| Low speed | 98 | 0.314 | 0.294 | 6 → 6 |
| **All test windows** | **6,803** | **0.642** | **0.283** | **1,574 → 59** |

Mean error fell on all three test drives. Overall 95th-percentile error fell from 1.643 m to 0.686 m. Neighboring forecasts share motion history, so the evaluation also samples every 20th frame. On those 342 nonoverlapping windows, the reduction was **55.2%**.

## What the average hides

All 12 low-speed misses occurred on drive 08. No frame crossed the one-meter threshold for both models. In five of the six ridge misses, the car moved less than half a meter over the next second. In every baseline miss, it moved over 1.5 meters.

At frame 4006, the car moved just 0.035 m. The constant velocity forecast missed by 0.039 m, while the ridge correction missed by 1.681 m. The next experiment should evaluate stops and departures separately on fresh drives, grouping adjacent frames from each maneuver.

## Reproduce the experiment

Use Python 3.10 or newer. NumPy is the only third-party dependency. These commands run from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py --database forecasts.sqlite
```

The tests use small in-memory fixtures and run offline. The evaluation downloads the official pose and calibration archives on first use, verifies their SHA-256 digests and caches them in `kitti-input/`. To use existing archives, supply `--data-dir PATH` with both `data_odometry_poses.zip` and `data_odometry_calib.zip`.

Omit `--database` for an in-memory run. To keep per-frame results, choose a new SQLite file each time. The script preserves existing result tables. Run this query against the saved database to inspect the 12 low-speed misses.

```sql
SELECT drive, frame, seconds, baseline_m, model_m, actual_displacement_m
FROM kitti_results
WHERE scenario = 'Low speed'
  AND (baseline_m > 1 OR model_m > 1)
ORDER BY drive, frame;
```

## Evaluation design

- **Split by drive.** The 23,201 recorded poses come from 11 labeled sequences. Drives 00 through 06 provide 15,097 training windows, drive 07 provides 1,081 validation windows and drives 08 through 10 provide 6,803 test windows.
- **Forecast in vehicle coordinates.** Past displacements are projected onto the forward and lateral axes at each forecast time. Features use up to one second of velocity, acceleration and heading history. Future positions enter only as evaluation targets and diagnostics.
- **Tune on validation data.** The baseline uses the best of three velocity lookbacks, 0.2, 0.5 and 1.0 seconds. The 0.2-second lookback and a ridge penalty of 0.01 minimized their respective validation errors. Training data alone determines feature scaling.
- **Assign scenarios before scoring.** Each window receives one label in priority order. Low speed means under 1 m/s, turning means a heading change of at least 5 degrees in the past second, and slowing or accelerating requires a speed change rate of at least 1 m/s² in magnitude. Other windows are steady.
- **Interpret the limits.** One meter is a diagnostic threshold. Only three drives were held out, and multiple windows can represent a single maneuver. This offline study uses recorded poses and cannot establish closed-loop vehicle behavior or safety.

## Data and attribution

[The KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), Andreas Geiger, Philip Lenz and Raquel Urtasun, CVPR 2012. This repository evaluates a custom forecasting task. Its scores are separate from the official KITTI odometry leaderboard. The original archives remain with the dataset provider.
