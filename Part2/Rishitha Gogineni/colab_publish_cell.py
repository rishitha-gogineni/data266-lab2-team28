# Colab cell: publish the Part 2 adapters, model card and image dataset to Hugging Face.
# Run this in a Colab notebook. No GPU needed. Nothing is retrained and nothing in Drive
# is modified; this only reads build/ and uploads.

HF_USERNAME = "Rishitha05479"

!pip -q install huggingface_hub

from google.colab import drive
from huggingface_hub import notebook_login
from pathlib import Path
import runpy, sys

drive.mount("/content/drive")

PROJECT = Path("/content/drive/MyDrive/DATA266_Part2_Project/Rishitha Gogineni")
BUILD = Path("/content/drive/MyDrive/data266_part2_build")

# Check the adapters are really there before asking for a login.
for run in ("run1", "run2"):
    folder = BUILD / "models" / run
    weights = list(folder.glob("adapter_model.*"))
    assert weights, f"No adapter weights in {folder}"
    print(f"{run}: {weights[0].name}, {weights[0].stat().st_size / 1e6:.1f} MB")

images = BUILD / "images"
count = sum(1 for _ in images.rglob("*.png"))
print(f"images: {count} files")

# Opens a box for a Hugging Face token. Create one at
# huggingface.co/settings/tokens with write access.
notebook_login()

# Load publish.py without importing the part2 package, the same way the matched KID
# cell did, then point its paths at Drive.
module = runpy.run_path(str(PROJECT / "src/part2/publish.py"), run_name="publish_loaded")
for name in ("push_models", "push_card", "push_images", "summary", "results", "model_card"):
    module[name].__globals__["BUILD"] = BUILD
    module[name].__globals__["IMAGES"] = images

push_models, push_card, push_images = module["push_models"], module["push_card"], module["push_images"]
final = module["results"]().get("selected_final")
assert final == "run2", f"Expected run2 as the selected final model, found {final}"

push_models(HF_USERNAME)          # both adapters
push_card(HF_USERNAME, final)     # model card on run2
push_images(HF_USERNAME)          # the 120 generated images

print("\nLinks for the report and README:")
for run in ("run1", "run2"):
    print(f"  https://huggingface.co/{HF_USERNAME}/data266-lab2-sd15-lora-{run}")
print(f"  https://huggingface.co/datasets/{HF_USERNAME}/data266-lab2-part2-generations")
