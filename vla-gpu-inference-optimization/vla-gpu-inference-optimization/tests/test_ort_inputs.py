import unittest
import numpy as np
from vla_gpu_bench.ort_backend import seeded_feeds


class OnnxInputTests(unittest.TestCase):
    def setUp(self):
        self.sig = {
            'img_cam1': {'shape': [1, 3, 4, 4], 'type': 'tensor(float)'},
            'img_cam3': {'shape': [1, 3, 4, 4], 'type': 'tensor(float)'},
            'mask_cam1': {'shape': [1], 'type': 'tensor(bool)'},
            'mask_cam3': {'shape': [1], 'type': 'tensor(bool)'},
            'lang_tokens': {'shape': [1, 24], 'type': 'tensor(int64)'},
            'lang_masks': {'shape': [1, 24], 'type': 'tensor(bool)'},
            'state': {'shape': [1, 32], 'type': 'tensor(float)'},
            'noise': {'shape': [1, 50, 32], 'type': 'tensor(float)'},
        }

    def test_reproducible_feeds(self):
        a = seeded_feeds(self.sig, seed=42, masked_third_camera=True)
        b = seeded_feeds(self.sig, seed=42, masked_third_camera=True)
        for key in a:
            self.assertTrue(np.array_equal(a[key], b[key]))
        self.assertFalse(a['mask_cam3'].any())
        self.assertTrue((a['img_cam3'] == -1).all())
        self.assertEqual(a['lang_tokens'].dtype, np.int64)
        self.assertEqual(a['lang_masks'].dtype, np.bool_)

    def test_bad_input_name(self):
        self.assertRaises(ValueError, seeded_feeds, {'unknown': {'shape': [1], 'type': 'tensor(float)'}}, 1)

if __name__ == '__main__':
    unittest.main()
