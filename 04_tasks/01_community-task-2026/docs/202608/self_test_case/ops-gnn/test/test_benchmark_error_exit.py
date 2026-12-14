import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch


BENCHMARK = (
    Path(__file__).resolve().parents[1] / "benchmark" / "run_benchmark.py"
)


def run_benchmark(*, shapes, dtypes, fail):
    torch = types.ModuleType("torch")
    torch.float32 = "torch.float32"
    torch.float16 = "torch.float16"
    torch.no_grad = lambda: lambda function: function
    torch.device = lambda name: types.SimpleNamespace(type=name)

    ops_gnn = types.ModuleType("ops_gnn")
    calls = []

    def probe(*args):
        calls.append(args)
        if fail:
            raise RuntimeError("fixture operator failure")

    ops_gnn.probe = probe
    output = io.StringIO()
    errors = io.StringIO()
    with patch.dict(sys.modules, {"torch": torch, "ops_gnn": ops_gnn}):
        with patch.object(sys, "path", sys.path.copy()):
            spec = importlib.util.spec_from_file_location("benchmark_under_test", BENCHMARK)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.SHAPES = {"probe": shapes}
            module.FACTORIES = {}
            module.DTYPES = {"default": dtypes}
            module.WRITE = output.write
            module.FLUSH = lambda: None
            argv = [
                str(BENCHMARK),
                "--op",
                "probe",
                "--iter",
                "1",
                "--warmup",
                "0",
                "--device",
                "cpu",
            ]
            with patch.object(sys, "argv", argv):
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    status = module.main()
    return status, output.getvalue(), errors.getvalue(), calls


class BenchmarkErrorExitTest(unittest.TestCase):
    def test_success_keeps_completion_output_and_zero_status(self):
        status, output, errors, calls = run_benchmark(
            shapes=[("tiny",)], dtypes=["torch.float32"], fail=False
        )

        self.assertEqual(status, 0)
        self.assertIn("tiny", output)
        self.assertIn("float32", output)
        self.assertTrue(output.endswith("Done.\n"))
        self.assertEqual(errors, "")
        self.assertEqual(calls, [()])

    def test_single_failed_case_returns_nonzero_with_context(self):
        status, output, errors, calls = run_benchmark(
            shapes=[("tiny",)], dtypes=["torch.float32"], fail=True
        )

        self.assertEqual(status, 1)
        self.assertIn("ERR", output)
        self.assertNotIn("Done.", output)
        self.assertIn("op=probe, shape=tiny, dtype=float32", errors)
        self.assertIn("fixture operator failure", errors)
        self.assertIn("1 case(s)", errors)
        self.assertEqual(calls, [()])

    def test_multiple_failed_cases_are_all_reported(self):
        status, output, errors, calls = run_benchmark(
            shapes=[("tiny-a",), ("tiny-b",)],
            dtypes=["torch.float32", "torch.float16"],
            fail=True,
        )

        self.assertEqual(status, 1)
        self.assertNotIn("Done.", output)
        self.assertIn("shape=tiny-a, dtype=float32", errors)
        self.assertIn("shape=tiny-b, dtype=float16", errors)
        self.assertIn("4 case(s)", errors)
        self.assertEqual(len(calls), 4)

    def test_cli_exit_status_matches_benchmark_result(self):
        driver = """
import runpy, sys, types
torch = types.ModuleType('torch')
torch.float32 = 'torch.float32'
torch.float16 = 'torch.float16'
torch.no_grad = lambda: lambda function: function
torch.device = lambda name: types.SimpleNamespace(type=name)
torch.randn = lambda *args, **kwargs: object()
ops_gnn = types.ModuleType('ops_gnn')
def probe(*args):
    if fail:
        raise RuntimeError('fixture operator failure')
for name in ('fps', 'gather_coo', 'gather_csr', 'grid_cluster', 'knn', 'nearest', 'random_walk', 'scatter', 'segment_coo', 'segment_csr', 'graclus_cluster'):
    setattr(ops_gnn, name, probe)
sys.modules['torch'] = torch
sys.modules['ops_gnn'] = ops_gnn
benchmark = sys.argv[1]
mode = sys.argv[2]
fail = mode == 'fail'
sys.argv = [benchmark, '--op', 'fps', '--iter', '1', '--warmup', '0', '--device', 'cpu']
runpy.run_path(benchmark, run_name='__main__')
"""
        statuses = {}
        for mode in ("success", "fail"):
            result = subprocess.run(
                [sys.executable, "-B", "-c", driver, str(BENCHMARK), mode],
                capture_output=True,
                text=True,
                check=False,
            )
            statuses[mode] = result.returncode
            if mode == "success":
                self.assertIn("Done.", result.stdout)
            else:
                self.assertNotIn("Done.", result.stdout)
                self.assertIn("benchmark failed: 8 case(s)", result.stderr)

        self.assertEqual(statuses, {"success": 0, "fail": 1})


if __name__ == "__main__":
    unittest.main()
