"""Check that the whole Part 3 model stack loads together, and record what worked.

Part 1 and Part 2 pinned different versions of transformers, and Part 3 is the first
place both stacks have to live in one process. Rather than guess a compatible set,
this loads every model Part 3 needs, measures what each costs on the GPU, and writes
the versions that actually worked to build/environment.json. Those become the pins.

Nothing here trains or generates anything for the report. It is a setup check.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

VISION_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_REPO = "Rishitha05479/data266-lab2-sd15-lora-run2"
EDIT_MODEL = "timbrooks/instruct-pix2pix"
CLIP_MODEL = "openai/clip-vit-base-patch32"
BUILD = Path(os.environ.get("PART3_BUILD", "build"))


def gpu_gb():
    return round(torch.cuda.memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else 0.0


def step(label, load):
    """Load one model, reporting what it cost and how long it took."""
    before, start = gpu_gb(), time.time()
    try:
        handle = load()
    except Exception as error:
        print(f"  FAILED  {label}: {type(error).__name__}: {error}")
        return None, {"loaded": False, "error": f"{type(error).__name__}: {error}"}
    after = gpu_gb()
    record = {"loaded": True, "gpu_gb": round(after - before, 2),
              "seconds": round(time.time() - start, 1)}
    print(f"  ok      {label}: {record['gpu_gb']} GB, {record['seconds']}s")
    return handle, record


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("No GPU. Switch the runtime to a GPU before running this.")
    dtype = torch.float16 if device == "cuda" else torch.float32
    results = {}

    print("Loading the four models Part 3 needs:")

    def vision():
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model = AutoModelForImageTextToText.from_pretrained(
            VISION_MODEL, torch_dtype=dtype, device_map=device)
        return model, AutoProcessor.from_pretrained(VISION_MODEL)

    def img2img():
        # The adapter was trained by applying peft to the UNet, so its keys are relative to the
        # UNet rather than prefixed "unet.". pipe.load_lora_weights expects the prefixed form and
        # would load nothing, which looks like success and produces base-model images. Wrapping
        # the UNet is the same call Part 2 used, and it accepts a Hub repo id.
        from diffusers import StableDiffusionImg2ImgPipeline
        from peft import PeftModel
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(BASE_MODEL, torch_dtype=dtype)
        if pipe.safety_checker is None:
            raise RuntimeError("no safety checker on the img2img pipeline")
        pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_REPO, is_trainable=False)
        attached = sum(1 for name, _ in pipe.unet.named_parameters() if "lora_" in name)
        if attached == 0:
            raise RuntimeError(f"{LORA_REPO} loaded but attached no LoRA tensors")
        print(f"          {attached} LoRA tensors attached to the UNet")
        return pipe.to(device)

    def edit():
        from diffusers import StableDiffusionInstructPix2PixPipeline
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            EDIT_MODEL, torch_dtype=dtype, safety_checker=None)
        return pipe.to(device)

    def clip():
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(CLIP_MODEL, torch_dtype=dtype).to(device)
        return model, CLIPProcessor.from_pretrained(CLIP_MODEL)

    held = []
    for label, loader in (("vision (Qwen2.5-VL)", vision), ("img2img + your LoRA", img2img),
                          ("instruct-pix2pix", edit), ("CLIP", clip)):
        handle, record = step(label, loader)
        results[label] = record
        held.append(handle)

    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if device == "cuda" else 0.0
    total = round(sum(r.get("gpu_gb", 0) for r in results.values()), 2)
    free = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if device == "cuda" else 0.0
    print(f"\nAll four resident: {total} GB of {free} GB, peak {peak} GB")

    def version(name):
        try:
            return __import__(name).__version__
        except Exception:
            return None

    record = {
        "all_loaded": all(r["loaded"] for r in results.values()),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "vram_gb": free, "resident_gb": total, "peak_gb": peak,
        "models": results,
        "versions": {name: version(name) for name in
                     ("torch", "transformers", "diffusers", "peft", "accelerate",
                      "huggingface_hub", "gradio", "pydantic")},
        "model_ids": {"vision": VISION_MODEL, "base": BASE_MODEL, "lora": LORA_REPO,
                      "edit": EDIT_MODEL, "clip": CLIP_MODEL},
    }
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "environment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["versions"], indent=2))
    print(f"\nwrote {BUILD / 'environment.json'}")
    if not record["all_loaded"]:
        print("At least one model did not load. Send the FAILED lines above.")
    return record


if __name__ == "__main__":
    main()
