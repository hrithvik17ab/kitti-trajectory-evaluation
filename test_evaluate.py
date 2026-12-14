"""Offline checks for the one-second driving benchmark. Run python -B test_evaluate.py."""

import io
import unittest
from zipfile import ZipFile

import numpy as np

from evaluate import drive_windows, fit_ridge


def straight_drive(turn_after_one_second=False):
    times = np.arange(31) / 10
    poses = np.tile(np.eye(3, 4), (len(times), 1, 1))
    poses[:, 2, 3] = 8 * times
    if turn_after_one_second:
        future = times > 1
        poses[future, 0, 3] = 2 * (times[future] - 1)
        poses[future, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    with ZipFile(io.BytesIO(), "w") as data:
        with data.open("dataset/sequences/00/times.txt", "w") as stream:
            np.savetxt(stream, times)
        with data.open("dataset/poses/00.txt", "w") as stream:
            np.savetxt(stream, poses.reshape(len(times), 12))
        return drive_windows(data, data, 0)


class EvaluationTests(unittest.TestCase):
    def test_constant_speed(self):
        sample = straight_drive()
        np.testing.assert_array_equal(sample["frame"], np.arange(10, 21))
        np.testing.assert_allclose(sample["target"], np.tile([8, 0], (11, 1)))
        errors = sample["baseline"] - sample["target"][:, None, :]
        np.testing.assert_allclose(errors, 0, atol=1e-10)

    def test_future_changes_only_the_label_at_anchor(self):
        original = straight_drive()
        changed = straight_drive(turn_after_one_second=True)
        self.assertEqual(original["time"][0], 1)
        for key in ("features", "baseline", "scenario"):
            np.testing.assert_array_equal(original[key][0], changed[key][0])
        np.testing.assert_allclose(changed["target"][0], [8, 2])

    def test_ridge_with_constant_features_predicts_mean_residual(self):
        features = np.ones((3, 4))
        residuals = np.array([[1, -1], [3, -2], [5, -3]])
        predict = fit_ridge(features, residuals, penalty=1)
        np.testing.assert_allclose(predict(features[:2]), [[3, -2], [3, -2]])


if __name__ == "__main__":
    unittest.main()
