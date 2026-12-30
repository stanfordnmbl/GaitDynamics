import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import torch

from example_usage import gait_dynamics as gd


class MotionInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opt = gd.parse_opt()
        self.opt.subject_osim_model = 'test.osim'
        self.opt.treadmill_speed = 0
        self.opt.height_m = 1.75
        self.opt.weight_kg = 70

    def load(self, *paths):
        self.opt.file_paths = list(paths)
        normalizer = Mock()
        normalizer.normalize.side_effect = lambda pose: pose
        with patch.dict('sys.modules', nimblephysics=Mock()), \
                patch.object(gd, 'get_model_offsets', return_value=torch.zeros(1)):
            return gd.MotionDataset(self.opt, normalizer)

    def test_skipped_trial_keeps_timestamps_and_masks_aligned(self):
        paths = []
        for name, start, count in [('short', 0, 151), ('valid', 20, 152)]:
            path = self.root / (name + '.mot')
            df = pd.DataFrame(0., index=range(count), columns=gd.OSIM_DOF_ALL[:23])
            df = df.drop(columns=['pelvis_tz', 'knee_angle_l'])
            df.insert(0, 'time', start + df.index / 100)
            path.write_text('inDegrees=no\nendheader\n' + df.to_csv(sep='\t', index=False))
            paths.append(path)

        dataset = self.load(*paths)
        self.assertEqual(dataset.file_names, ['valid.mot'])
        self.assertEqual(len(dataset.rot_mat_trials), 1)
        self.assertEqual(len(dataset.time_column), 1)
        self.assertEqual(dataset.time_column[0].iloc[0], 20)
        windows, _, _ = dataset.get_overlapping_wins(self.opt.kinematic_diffusion_col_loc, 150)
        self.assertCountEqual(windows[0].missing_col, ['pelvis_tz', 'knee_angle_l', 'knee_angle_l_vel'])
        for col in windows[0].missing_col:
            self.assertFalse(windows[0].mask[:, self.opt.model_states_column_names.index(col)].any())

    def test_missing_header_terminator(self):
        path = self.root / 'invalid.mot'
        path.write_text('inDegrees=no\n')
        with self.assertRaisesRegex(ValueError, 'endheader'):
            self.load(path)

    def test_duplicate_time(self):
        path = self.root / 'invalid.mot'
        path.write_text('inDegrees=yes\nendheader\ntime\n0\n0\n')
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            self.load(path)
