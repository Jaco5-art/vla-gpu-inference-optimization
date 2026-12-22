import unittest
import numpy as np
from vla_gpu_bench.core import compare_arrays, fixed_length_tokens, latency_stats, count_successes


class CoreTests(unittest.TestCase):
    def test_metrics(self):
        r = latency_stats([10, 20, 30, 40, 50])
        self.assertEqual(r['p50_ms'], 30.0)
        self.assertGreater(r['p99_ms'], 49)
        self.assertRaises(ValueError, latency_stats, [])
        self.assertRaises(ValueError, latency_stats, [float('nan')])

    def test_action_parity(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.float32)
        b = a + 0.1
        r = compare_arrays(a, b)
        self.assertAlmostEqual(r['mae'], 0.1, places=5)
        self.assertRaises(ValueError, compare_arrays, a, b[:, :1])

    def test_token_width(self):
        token = np.arange(20, dtype=np.int64)[None, :]
        mask = np.ones_like(token, dtype=bool)
        cut, cm = fixed_length_tokens(token, mask, 16)
        self.assertEqual(cut.shape, (1, 16))
        pad, pm = fixed_length_tokens(token, mask, 24)
        self.assertEqual(pad.shape, (1, 24))
        self.assertTrue(np.array_equal(pad[0, 20:], np.zeros(4)))
        self.assertFalse(pm[0, 20:].any())
        self.assertRaises(ValueError, fixed_length_tokens, token, mask, 0)

    def test_success(self):
        self.assertEqual(count_successes([True, False, True])['success_pct'], 66.667)

if __name__ == '__main__':
    unittest.main()
