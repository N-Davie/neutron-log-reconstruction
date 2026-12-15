"""Contract checks based only on deterministic synthetic data."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from compare_caliper import compare
from reconstruct import demo, reconstruct


class TestAlgorithmContracts(unittest.TestCase):
    def run_model(self, frame, *, refit=False):
        return reconstruct(frame, 'MD', 'NK', 'RHOB', 'GR', ['BK'],
                           (1600, 1630), 5, 'DS', refit=refit)

    def test_blind_and_buffer_targets_cannot_change_blind_predictions(self):
        frame = demo()
        result, scores, audit = self.run_model(frame)
        self.assertIsNone(result)
        blind = frame.MD.ge(1600) & frame.MD.lt(1630)
        excluded = frame.MD.ge(1595) & frame.MD.lt(1635)
        train = frame.NK.notna() & ~excluded
        self.assertEqual(scores.train.tolist(), [int(train.sum())] * 3)
        np.testing.assert_array_equal(audit.MD, frame.MD[blind])
        altered = frame.copy()
        altered.loc[excluded, 'NK'] += 10
        _, _, second = self.run_model(altered)
        np.testing.assert_allclose(second.predicted, audit.predicted)
        np.testing.assert_allclose(second.measured, audit.measured + 10)

    def test_blind_metrics_agree_with_audit_and_are_repeatable(self):
        frame = demo()
        _, scores, audit = self.run_model(frame)
        _, repeat_scores, repeat_audit = self.run_model(frame)
        pd.testing.assert_frame_equal(scores, repeat_scores)
        pd.testing.assert_frame_equal(audit, repeat_audit)
        err = audit.predicted - audit.measured
        row = scores.set_index('model').loc['MLP']
        self.assertAlmostEqual(row.MAE, np.abs(err).mean())
        self.assertAlmostEqual(row.RMSE, np.sqrt(np.square(err).mean()))
        self.assertAlmostEqual(
            row.R2, 1 - np.square(err).sum() /
            np.square(audit.measured - audit.measured.mean()).sum())

    def test_paired_comparison_uses_common_rows_and_pools_by_sample(self):
        frame = demo()
        frame.loc[[10, 11], 'DS'] = [0, np.inf]
        frame.loc[305, 'BK'] = 0
        frame.loc[610, 'NK'] = np.nan
        original = frame.copy(deep=True)
        predictions, scores = compare(
            frame, 'MD', 'NK', 'RHOB', 'GR', ['BK'], 'DS', 1500, 1563, 30, 5)
        pd.testing.assert_frame_equal(frame, original)
        valid = frame.MD.ge(1500) & frame.MD.lt(1563)
        valid.loc[[10, 11, 305, 610]] = False
        np.testing.assert_array_equal(predictions.MD, frame.MD[valid])
        np.testing.assert_array_equal(predictions.measured, frame.NK[valid])
        self.assertTrue(predictions.MD.is_unique)
        for label in ('without_DS', 'with_DS'):
            row = scores[(scores.scope == 'pooled') & (scores.model == label)].iloc[0]
            self.assertEqual(row.n, int(valid.sum()))
            expected_rmse = np.sqrt(np.square(predictions[label] - predictions.measured).mean())
            self.assertAlmostEqual(row.RMSE, expected_rmse)

    def test_invalid_depth_is_not_hidden_by_comparison_filter(self):
        for bad_depth in [np.nan, np.inf, 1500.0, 1499.0]:
            with self.subTest(depth=bad_depth):
                frame = demo()
                frame.loc[1, 'MD'] = bad_depth
                frame.loc[1, 'DS'] = np.nan
                with self.assertRaisesRegex(ValueError, 'MD.*strictly increasing'):
                    compare(frame, 'MD', 'NK', 'RHOB', 'GR', ['BK'], 'DS',
                            1500, 1560, 30, 5)

    def test_cli_retains_measured_zero_and_does_not_fill_bad_caliper(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source, out = folder / 'well.csv', folder / 'result'
            frame = demo()
            frame.loc[0, 'NK'] = 0
            frame.loc[2200, 'NK'] = -999.25
            frame.loc[2200, 'DS'] = 0
            frame.to_csv(source, index=False)
            original = source.read_bytes()
            run = subprocess.run(
                [sys.executable, str(root / 'reconstruct.py'), str(source),
                 '--caliper', 'DS', '--holdout', '1600', '1630', '--out', str(out)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(source.read_bytes(), original)
            logs = pd.read_csv(out / 'logs.csv')
            self.assertEqual(logs.loc[0, 'NK_FILLED'], 0)
            self.assertEqual(logs.loc[0, 'NK_SOURCE'], 'measured')
            self.assertTrue(pd.isna(logs.loc[2200, 'NK_FILLED']))
            self.assertEqual(logs.loc[2200, 'NK_SOURCE'], 'missing')
            self.assertEqual(logs.loc[2201, 'NK_SOURCE'], 'predicted')
            self.assertTrue(np.isfinite(logs.loc[2201, 'NK_FILLED']))
            self.assertEqual(len(pd.read_csv(out / 'blind.csv')), 300)
            self.assertEqual(set(pd.read_csv(out / 'metrics.csv').model),
                             {'Mean', 'Ridge', 'MLP'})
            self.assertTrue((out / 'blind.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
