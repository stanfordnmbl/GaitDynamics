import unittest

import torch

from data.scaler import MinMaxScaler


class IncrementalScalerTests(unittest.TestCase):
    def test_chunked_fit_matches_full_fit_with_constant_channels(self):
        samples = torch.tensor([
            [-7., 20., 4.], [-3., 14., 4.], [9., -2., 4.], [2., 10., 4.],
        ])
        expected = MinMaxScaler(feature_range=(-10, 10)).fit(samples)
        chunked = MinMaxScaler(feature_range=(-10, 10))
        for batch in (samples[:2], samples[2:3], samples[3:]):
            chunked.partial_fit(batch)
        self.assertEqual(chunked.n_samples_seen_, len(samples))
        actual = chunked.transform(samples.clone())
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected.transform(samples.clone()))
        torch.testing.assert_close(chunked.inverse_transform(actual), samples)

    def test_fit_resets_previous_bounds(self):
        scaler = MinMaxScaler().partial_fit(torch.tensor([[-10.], [20.]]))
        current = torch.tensor([[1.], [3.]])
        scaler.fit(current)
        self.assertEqual(scaler.n_samples_seen_, len(current))
        torch.testing.assert_close(scaler.transform(current), torch.tensor([[-1.], [1.]]))

    def test_changed_feature_count_does_not_broadcast(self):
        scaler = MinMaxScaler().partial_fit(torch.zeros(2, 2))
        with self.assertRaises(ValueError):
            scaler.partial_fit(torch.ones(2, 1))
        self.assertEqual(scaler.n_samples_seen_, 2)
