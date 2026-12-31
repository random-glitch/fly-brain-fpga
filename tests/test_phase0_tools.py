"""Unit tests for Phase 0 analysis, data-fetching, and baseline runner utilities."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "sim"))

import connectome_stats  # noqa: E402
import fetch_data  # noqa: E402
import run_neuroplasticfly  # noqa: E402
import run_shiu_sugar  # noqa: E402

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


class TestPhase0Tools(unittest.TestCase):
    def test_analyze_arrays_synthetic_connectome(self):
        pre = np.array([0, 0, 0, 1, 2, 3, 4, 5], dtype=np.int64)
        post = np.array([1, 2, 3, 4, 5, 6, 7, 0], dtype=np.int64)
        w = np.array([10, -3, 300, -500, 4, 5, -2405, 1897], dtype=np.int64)

        stats = connectome_stats.analyze_arrays(
            pre,
            post,
            w,
            bank_counts=(4,),
            spike_counts=(2,),
            trials=5,
            seed=42,
        )
        self.assertEqual(stats["n_neurons"], 8)
        self.assertEqual(stats["edges"], 8)
        self.assertEqual(stats["synapses"], int(np.abs(w).sum()))
        self.assertEqual(stats["w_min"], -2405)
        self.assertEqual(stats["w_max"], 1897)
        self.assertEqual(stats["edges_ge_5"], 6)
        self.assertEqual(stats["over_9bit_signed"], 4)
        self.assertEqual(stats["over_13bit_signed"], 0)
        self.assertEqual(stats["fanout_max"], 3)
        self.assertEqual(stats["fanin_max"], 1)
        self.assertIn(4, stats["banks"])
        self.assertIn(2, stats["banks"][4]["random_spike_loads"])

    @unittest.skipUnless(HAS_PYARROW, "pyarrow not installed in this interpreter")
    def test_analyze_parquet_cli_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "Connectivity_test.parquet"
            table = pa.table(
                {
                    "Presynaptic_Index": [0, 0, 1, 2],
                    "Postsynaptic_Index": [1, 2, 3, 0],
                    "Excitatory x Connectivity": [5, -10, 300, 2],
                }
            )
            pq.write_table(table, pq_path)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = connectome_stats.main([str(pq_path), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["n_neurons"], 4)
            self.assertEqual(out["edges"], 4)
            self.assertEqual(out["edges_ge_5"], 3)
            self.assertEqual(out["over_9bit_signed"], 1)
            self.assertEqual(out["over_13bit_signed"], 0)

    def test_resolve_connectome_files_and_filter_ids(self):
        base = Path("/tmp/dummy_model")
        comp783, con783 = run_shiu_sugar.resolve_connectome_files(base, "783")
        self.assertEqual(comp783.name, "Completeness_783.csv")
        self.assertEqual(con783.name, "Connectivity_783.parquet")

        comp630, con630 = run_shiu_sugar.resolve_connectome_files(base, "630")
        self.assertIn("630", comp630.name)
        self.assertIn("630", con630.name)

        with self.assertRaises(ValueError):
            run_shiu_sugar.resolve_connectome_files(base, "999")

        present, missing = run_shiu_sugar.filter_present_ids([10, 20, 30], {10, 30, 40})
        self.assertEqual(present, [10, 30])
        self.assertEqual(missing, [20])

    def test_fetch_data_existing_repo_short_circuits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in fetch_data.REPOS:
                (root / name / ".git").mkdir(parents=True)
            with mock.patch.object(fetch_data.subprocess, "run") as m_run:
                rc = fetch_data.main(["--dest", str(root)])
            self.assertEqual(rc, 0)
            m_run.assert_not_called()

    def test_neuroplasticfly_curve_parser_and_gate_pass_and_fail(self):
        curves = {
            "learn": {
                "dc2": {"0": [-10.0, 0.5], "30": [1.0, 0.4]},
                "d": {"0": [-9.5, 0.4], "30": [-8.1, 0.5]},
            },
            "lesion": {
                "dc2": {"0": [-10.0, 0.5], "30": [-9.9, 0.5]},
                "d": {"0": [-9.5, 0.4], "30": [-9.4, 0.4]},
            },
            "shuffle": {
                "dc2": {"0": [-10.0, 0.5], "30": [-9.2, 0.6]},
                "d": {"0": [-9.5, 0.4], "30": [-9.3, 0.4]},
            },
            "reversed": {
                "dc2": {"0": [-10.0, 0.5], "30": [-9.1, 0.5]},
                "d": {"0": [-9.5, 0.4], "30": [1.2, 0.4]},
            },
        }
        parsed = run_neuroplasticfly.parse_condition_curves(curves)
        self.assertAlmostEqual(parsed["learn"]["dc2"]["delta_hz"], 11.0)
        self.assertAlmostEqual(parsed["learn"]["d"]["delta_hz"], 1.4)

        gate = run_neuroplasticfly.evaluate_phase0_gate(parsed)
        self.assertTrue(gate["pass"])
        self.assertTrue(all(gate["checks"].values()))

        parsed["lesion"]["dc2"]["delta_hz"] = 6.0
        gate_fail = run_neuroplasticfly.evaluate_phase0_gate(parsed)
        self.assertFalse(gate_fail["pass"])
        self.assertFalse(gate_fail["checks"]["lesion_small"])


if __name__ == "__main__":
    unittest.main()
