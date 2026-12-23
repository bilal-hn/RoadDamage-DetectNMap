import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ml.train import data_fingerprints, train, verify_resume_data


class TrainingResumeTests(unittest.TestCase):
    def test_relocated_resume_preserves_older_checkpoints_before_next_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "old" / "data.yaml"
            relocated = root / "new" / "data.yaml"
            relocated.parent.mkdir()
            relocated.write_text("train: images/train\n", encoding="utf-8")
            manifest = relocated.with_name("manifest.json")
            manifest.write_text('{"seed":42}', encoding="utf-8")
            hashes = data_fingerprints(relocated)

            run_dir = root / "run"
            checkpoint = run_dir / "weights" / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            inputs = run_dir / "run-inputs.json"
            inputs.write_text(json.dumps({"data": str(original), **hashes}), encoding="utf-8")

            model = Mock()
            model.ckpt = {"epoch": 3, "optimizer": {}, "train_args": {"data": str(original)}}

            def interrupt_after_recording(**kwargs):
                self.assertEqual(kwargs["data"], str(relocated))
                self.assertEqual(kwargs["save_dir"], str(run_dir))
                record_inputs = model.add_callback.call_args.args[1]
                record_inputs(SimpleNamespace(args=SimpleNamespace(data=relocated), save_dir=run_dir))
                raise InterruptedError

            model.train.side_effect = interrupt_after_recording
            modules = {
                "torch": SimpleNamespace(__version__="test"),
                "ultralytics": SimpleNamespace(__version__="test", YOLO=Mock(return_value=model)),
            }
            args = SimpleNamespace(data=relocated, device="cpu", output=run_dir.parent,
                                   resume=checkpoint, model="yolo11n.pt", fraction=1.0)
            with patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(FileNotFoundError, r"Restore weights/best\.pt, results\.csv"):
                    train(args)
                modules["ultralytics"].YOLO.assert_not_called()

                checkpoint.with_name("best.pt").touch()
                (run_dir / "results.csv").write_text("epoch\n4\n", encoding="utf-8")
                with self.assertRaises(InterruptedError):
                    train(args)

            self.assertEqual(verify_resume_data(model, checkpoint, hashes)["data"], str(original))
            model.ckpt["train_args"]["data"] = str(relocated)
            self.assertEqual(verify_resume_data(model, checkpoint, hashes)["data_paths"],
                             [str(original), str(relocated)])
            model.ckpt["train_args"]["data"] = str(original)
            manifest.write_text('{"seed":43}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original training split"):
                verify_resume_data(model, checkpoint, data_fingerprints(relocated))
            model.ckpt["train_args"]["data"] = str(root / "unrecorded.yaml")
            with self.assertRaisesRegex(ValueError, "absent from the training record"):
                verify_resume_data(model, checkpoint, hashes)
