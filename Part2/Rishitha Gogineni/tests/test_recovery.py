"""CPU-only tests for disconnect recovery and incremental output persistence."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file

from part2 import generate, train


class TinyAdapter(torch.nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([initial], dtype=torch.float32))

    def save_pretrained(self, folder, safe_serialization=True):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({"weight": self.weight.detach().clone()}, str(folder / "adapter_model.safetensors"))


class SimpleScaler:
    def state_dict(self):
        return {"scale": 1.0}

    def load_state_dict(self, state):
        self.scale = state["scale"]


class RecoveryTests(unittest.TestCase):
    def test_checkpoint_restores_existing_adapter_without_loading_another(self):
        config = train.checkpoint_config(4, 1e-4, 1, 4, 512, 100, 500)
        old = TinyAdapter(3.25)
        old_opt = torch.optim.AdamW(old.parameters(), lr=1e-4)
        old_opt.zero_grad()
        (old.weight * 2).sum().backward()
        old_opt.step()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run1_checkpoint"
            train.save_checkpoint(folder, old, old_opt, SimpleScaler(), 10, 25.0, config, 256)
            # An incomplete write from a disconnected session must not be resumed.
            (folder / ".step_0000020.incomplete").mkdir()
            fresh = TinyAdapter(-10.0)
            fresh_opt = torch.optim.AdamW(fresh.parameters(), lr=1e-4)
            def load_into_existing(model, weights, adapter_name):
                self.assertEqual(adapter_name, "default")
                with torch.no_grad():
                    model.weight.copy_(weights["weight"])
            fake_peft = types.ModuleType("peft")
            fake_utils = types.ModuleType("peft.utils")
            fake_load = types.ModuleType("peft.utils.save_and_load")
            fake_load.set_peft_model_state_dict = load_into_existing
            with patch.dict(sys.modules, {"peft": fake_peft, "peft.utils": fake_utils,
                                          "peft.utils.save_and_load": fake_load}):
                step, elapsed, peak = train.load_checkpoint(
                    folder, fresh, fresh_opt, SimpleScaler(), config)
                self.assertEqual((step, elapsed, peak), (10, 25.0, 256))
                self.assertTrue(torch.allclose(fresh.weight, old.weight))
                self.assertTrue(fresh_opt.state_dict()["state"])
                with self.assertRaisesRegex(ValueError, "configuration does not match"):
                    train.load_checkpoint(folder, fresh, fresh_opt, SimpleScaler(),
                                          {**config, "rank": 32})

    def test_checkpoints_keep_two_most_recent_complete_saves(self):
        config = train.checkpoint_config(4, 1e-4, 1, 4, 512, 100, 500)
        model = TinyAdapter(1.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for step in (10, 20, 30):
                train.save_checkpoint(folder, model, optimizer, SimpleScaler(),
                                      step, float(step), config)
            self.assertEqual([x.name for x in sorted(folder.glob("step_*"))],
                             ["step_0000020", "step_0000030"])


class FakePipeline:
    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def __call__(self, text, num_inference_steps, guidance_scale, generator):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated Colab disconnect")
        return types.SimpleNamespace(images=[Image.new("RGB", (8, 8), "white")],
                                     nsfw_content_detected=[False])


class GenerationTests(unittest.TestCase):
    def test_interrupted_generation_resumes_missing_images(self):
        prompt_rows = [{"id": "in01", "kind": "in_domain", "text": "test image"},
                       {"id": "in02", "kind": "in_domain", "text": "another image"}]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = FakePipeline(fail_after=2)
            with patch.object(generate, "IMAGES", root / "images"), \
                 patch.object(generate, "load_prompts", return_value=prompt_rows), \
                 patch.object(generate, "pipeline_for", return_value=first):
                with self.assertRaisesRegex(RuntimeError, "disconnect"):
                    generate.generate(models=("base",))
                path = root / "images" / "metadata.jsonl"
                self.assertEqual(len(path.read_text().splitlines()), 2)
                second = FakePipeline()
                with patch.object(generate, "pipeline_for", return_value=second):
                    records = generate.generate(models=("base",))
                self.assertEqual(len(records), 4)
                self.assertEqual(second.calls, 2)
                self.assertEqual(len(path.read_text().splitlines()), 4)
                self.assertTrue(all(not r["blocked_nsfw"] for r in records))


if __name__ == "__main__":
    unittest.main()

class BlindingTests(unittest.TestCase):
    def test_human_sheet_does_not_reveal_model_names_in_image_paths(self):
        from part2 import evaluate
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp)
            all_rows = []
            for index in range(25):
                for name in ("base", "run1"):
                    filename = f"{name}/in{index:02d}_seed0.png"
                    path = build / "images" / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (8, 8), "white").save(path)
                    all_rows.append({"model": name, "prompt_id": f"in{index:02d}",
                                     "seed": 0, "prompt": f"example {index}",
                                     "file_name": filename, "blocked_nsfw": False})
            with patch.object(evaluate, "BUILD", build), \
                 patch.object(evaluate, "IMAGES", build / "images"), \
                 patch.object(evaluate, "records", return_value=all_rows):
                sheet_path = evaluate.human_sheet("run1")
                import csv
                with sheet_path.open(newline="") as stream:
                    pairs = list(csv.DictReader(stream))
                self.assertEqual(len(pairs), 25)
                self.assertTrue(all("base" not in r["left_image"] and
                                    "run1" not in r["right_image"] for r in pairs))
                self.assertTrue(all((build / r["left_image"]).exists() for r in pairs))
                self.assertTrue(all((build / r["right_image"]).exists() for r in pairs))
