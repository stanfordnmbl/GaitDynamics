import tempfile
import unittest
from pathlib import Path

import pandas as pd

from example_usage.gait_dynamics import convertDfToGRFMot


class GRFMotTests(unittest.TestCase):
    def test_declared_width_includes_time_and_both_plates(self):
        columns = [f'calcn_{side}_force_{kind}{axis}'
                   for side in 'rl' for kind in ('v', 'normed_cop_') for axis in 'xyz']
        df = pd.DataFrame({col: [i, i + 100] for i, col in enumerate(columns)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'grf.mot'
            convertDfToGRFMot(df, str(path), 0.01, [20.01, 20.02])
            lines = path.read_text().splitlines()

        end = lines.index('endheader')
        header = dict(line.split('=', 1) for line in lines[:end])
        labels = lines[end + 1].split('\t')
        rows = [line.split('\t') for line in lines[end + 2:]]
        self.assertEqual(int(header['nColumns']), len(labels))
        self.assertEqual(len(labels), 19)
        self.assertEqual(int(header['nRows']), len(rows))
        self.assertEqual(len(rows), 2)
        for i, row in enumerate(rows):
            self.assertEqual(len(row), len(labels))
            values = dict(zip(labels, map(float, row)))
            self.assertAlmostEqual(values['time'], 20.01 + i * 0.01)
            self.assertEqual(values['force1_vx'], 100 * i)
            self.assertEqual(values['force2_pz'], 100 * i + 11)
            self.assertEqual(values['torque2_z'], 0.0)
