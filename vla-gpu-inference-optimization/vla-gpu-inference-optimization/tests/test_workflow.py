import unittest
from pathlib import Path
from vla_gpu_bench.core import WIDTHS, SUITES


class WorkflowTests(unittest.TestCase):
    def test_ablation_command_count(self):
        import importlib.util
        path = Path(__file__).resolve().parents[1] / 'scripts' / 'ablate_token_width.py'
        spec = importlib.util.spec_from_file_location('ablation', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cmds = mod.commands(Path('/tmp/repo'), 24, episodes=10, seed=42)
        self.assertEqual(len(cmds), 5)
        self.assertIn('--width', cmds[0])
        self.assertTrue(any('libero_object' in cmd for cmd in cmds))
        self.assertEqual(WIDTHS, (16, 24, 32))
        self.assertEqual(len(SUITES), 2)

    def test_reference_metrics_protocols(self):
        import json
        path = Path(__file__).resolve().parents[1] / 'reference' / 'benchmark_profile.json'
        d = json.loads(path.read_text())
        main, paired = d['main_protocol'], d['paired_protocol']
        self.assertEqual(main['onnx_width32']['spatial_success_pct'], 71.0)
        self.assertEqual(main['onnx_width32']['object_success_pct'], 87.0)
        self.assertEqual(main['onnx_width24']['uniform_ort_p99_ms'], 587.7)
        self.assertEqual(paired['pytorch_amp']['spatial_success_pct'], 56.7)
        self.assertEqual(paired['onnx_cuda']['spatial_success_pct'], 33.0)

if __name__ == '__main__':
    unittest.main()
