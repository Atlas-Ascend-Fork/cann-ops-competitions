import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


BENCHMARK = (
    Path(__file__).resolve().parents[1] / "benchmark" / "run_benchmark.py"
)
OP_NAMES = (
    "fps",
    "gather_coo",
    "gather_csr",
    "grid_cluster",
    "knn",
    "nearest",
    "random_walk",
    "scatter",
    "segment_coo",
    "segment_csr",
    "graclus_cluster",
)


def load_benchmark():
    torch = types.ModuleType("torch")
    torch.float32 = "torch.float32"
    torch.float16 = "torch.float16"
    torch.no_grad = lambda: lambda function: function
    torch.device = lambda name: types.SimpleNamespace(type=name)

    calls = []
    ops_gnn = types.ModuleType("ops_gnn")
    for name in OP_NAMES:
        setattr(ops_gnn, name, lambda *args, _name=name: calls.append((_name, args)))

    with patch.dict(sys.modules, {"torch": torch, "ops_gnn": ops_gnn}):
        with patch.object(sys, "path", sys.path.copy()):
            spec = importlib.util.spec_from_file_location(
                "benchmark_reduce_config_under_test", BENCHMARK
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    return module, calls


def run_cli(module, op_name, shape, reduce="sum"):
    output = io.StringIO()
    errors = io.StringIO()
    module.SHAPES = {op_name: [shape]}
    module.DTYPES = {"default": [module.torch.float32]}
    module.WRITE = output.write
    module.FLUSH = lambda: None
    argv = [
        str(BENCHMARK),
        "--op",
        op_name,
        "--iter",
        "1",
        "--warmup",
        "0",
        "--device",
        "cpu",
        "--reduce",
        reduce,
    ]
    with patch.object(sys, "argv", argv):
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = module.main()
    return status, output.getvalue(), errors.getvalue()


class BenchmarkReduceConfigTest(unittest.TestCase):
    def test_reduction_factories_receive_requested_reduce_and_run(self):
        module, calls = load_benchmark()
        observed = []
        for op_name, dimensions, helper_name in (
            ("scatter", (3, 2, 2), "_scatter"),
            ("segment_coo", (4, 2), "_segment_coo"),
            ("segment_csr", (4, 2), "_segment_csr"),
        ):
            with self.subTest(op=op_name):
                calls.clear()
                helper_calls = []
                setattr(
                    module,
                    helper_name,
                    lambda *args: helper_calls.append(args) or ["fixture inputs"],
                )
                status, output, errors = run_cli(
                    module, op_name, ("tiny", *dimensions), reduce="max"
                )

                self.assertIn(status, (None, 0))
                self.assertNotIn("ERR", output)
                self.assertIn("Done.", output)
                self.assertEqual(errors, "")
                self.assertEqual(helper_calls[0][-3], "max")
                self.assertEqual(len(calls), 1)
                observed.append(op_name)

        self.assertEqual(observed, ["scatter", "segment_coo", "segment_csr"])

    def test_non_reduction_factory_keeps_existing_signature(self):
        module, calls = load_benchmark()
        module.FACTORIES["gather_csr"] = (
            lambda size, segments, dtype, device: [size, segments, dtype, device]
        )

        status, output, errors = run_cli(
            module, "gather_csr", ("tiny", 4, 2)
        )

        self.assertIn(status, (None, 0))
        self.assertNotIn("ERR", output)
        self.assertIn("Done.", output)
        self.assertEqual(errors, "")
        self.assertEqual(calls[0][0], "gather_csr")
        self.assertEqual(calls[0][1][:2], (4, 2))


if __name__ == "__main__":
    unittest.main()
