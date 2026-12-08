"""Configuration regressions runnable without CUDA or LeRobot."""

import json
from pathlib import Path
import tempfile
import unittest

from partial_vlm_unfreeze.experiment import read_experiment

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_training_variants_preserve_shared_training_settings(self):
        for variant in ("baseline", "b1", "b2"):
            plan = read_experiment(ROOT / "configs/common.json", ROOT / f"configs/{variant}.json", "train")
            self.assertEqual(plan["training"]["steps"], 80000)
            self.assertEqual(plan["training"]["save_freq"], 20000)
            self.assertEqual(plan["training"]["batch_size"], 8)
            self.assertEqual(plan["policy"]["variant"], variant)

    def test_smoke_changes_only_step_worker_and_save_settings(self):
        common, variant = ROOT / "configs/common.json", ROOT / "configs/b1.json"
        train = read_experiment(common, variant, "train")
        smoke = read_experiment(common, variant, "smoke")
        self.assertEqual(train["policy"], smoke["policy"])
        self.assertEqual(smoke["training"]["steps"], 100)
        self.assertEqual(smoke["training"]["num_workers"], 0)
        self.assertEqual(smoke["training"]["save_freq"], 100)

    def test_invalid_layer_counts_fail_before_training(self):
        data = json.loads((ROOT / "configs/b1.json").read_text())
        data["text_top_k"] = -1
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read_experiment(ROOT / "configs/common.json", path, "train")


if __name__ == "__main__":
    unittest.main()
