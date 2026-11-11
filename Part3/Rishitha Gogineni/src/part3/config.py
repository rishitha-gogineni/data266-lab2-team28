"""Model identifiers and the few numbers the pipeline is fixed at.

The versions these run under are recorded in build/environment.json rather than assumed, and
the identifiers match the ones checked there.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("PART3_BUILD", ROOT / "build"))
TRACES = BUILD / "traces"
IMAGES = BUILD / "images"
DATA = ROOT / "data"

VISION_MODEL = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
BASE_MODEL = os.environ.get("BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
LORA_REPO = os.environ.get("LORA_REPO", "Rishitha05479/data266-lab2-sd15-lora-run2")
EDIT_MODEL = os.environ.get("EDIT_MODEL", "timbrooks/instruct-pix2pix")
CLIP_MODEL = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")

# Fixed so two runs of the same scenario are comparable, as in Part 2.
SEED = int(os.environ.get("PART3_SEED", "266"))
STEPS = int(os.environ.get("PART3_STEPS", "30"))
GUIDANCE = float(os.environ.get("PART3_GUIDANCE", "7.5"))
IMAGE_GUIDANCE = float(os.environ.get("PART3_IMAGE_GUIDANCE", "1.5"))
STRENGTH = float(os.environ.get("PART3_STRENGTH", "0.6"))

# The critic accepts at or above this CLIP similarity, when it has no other objection.
#
# Left absolute on purpose, which is a known weakness: CLIP prompt scores are not
# comparable across images, so a low-baseline input like sty01's sepia photograph falls
# below this whatever the system does. The grading rubric was made relative for that
# reason; this was not, so the run measures the effect. See P1 in data/PREDICTIONS.md.
# Do not tune this to make a case pass.
ACCEPT_CLIP = float(os.environ.get("PART3_ACCEPT_CLIP", "0.28"))
