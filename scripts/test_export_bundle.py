import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from export_bundle import evaluation_provenance, training_provenance, verify_training_robot
from export_groot_native import checkpoint_steps


class ExportBundleTests(unittest.TestCase):
    def test_training_steps_come_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native = root / "checkpoint-7500"
            native.mkdir()
            self.assertEqual(checkpoint_steps(native), 7500)
            (native / "trainer_state.json").write_text('{"global_step": 7300}', encoding="utf-8")
            self.assertEqual(checkpoint_steps(native), 7300)

            lerobot = root / "checkpoints" / "003000"
            state = lerobot / "training_state"
            state.mkdir(parents=True)
            model = lerobot / "pretrained_model"
            self.assertEqual(training_provenance(model), {"training_steps": 3000})
            (state / "training_step.json").write_text('{"step": 2800}', encoding="utf-8")
            self.assertEqual(training_provenance(model), {"training_steps": 2800})
            self.assertEqual(training_provenance(root), {})

    def test_cli_requires_exec_steps(self):
        script = Path(__file__).with_name("export_bundle.py")
        result = subprocess.run([
            sys.executable, str(script), "--run", "trial", "--family", "act",
            "--robot-id", "robot", "--id", "test", "--version", "v1", "--out", "unused.zip",
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--exec-steps", result.stderr)

    def test_evaluation_requires_same_exec_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "eval.json"
            report.write_text(json.dumps({"tag": "test-eval", "config": {"exec_steps": 10}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "config.exec_steps=10.*--exec-steps=8"):
                evaluation_provenance(report, 8)
            self.assertEqual(evaluation_provenance(report, 10), {"eval_tag": "test-eval", "eval_exec_steps": 10})

    def test_rejects_dataset_fps_different_from_embodiment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            meta = root / "meta"
            meta.mkdir()
            (meta / "info.json").write_text(json.dumps({"fps": 30}), encoding="utf-8")
            (root / "train_config.json").write_text(json.dumps({"dataset": {"root": str(root)}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "control_hz=25.*fps=30"):
                verify_training_robot(root, "robot", "embodiment", [], 25)


if __name__ == "__main__":
    unittest.main()
