import os
import warnings
from pathlib import Path

# Lets PyTorch reuse fragmented GPU memory; must be set before CUDA initializes.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


MODEL_ID = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
# Pixel budget per image when answering; one image uses up to this many 28x28 patches.
ANSWER_PATCHES = int(os.environ.get("ANSWER_PATCHES", "768"))


def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fit(image, patches):
    """Downscale so the image needs at most `patches` 28x28 patches; never upscale."""
    limit = patches * 28 * 28
    pixels = image.width * image.height
    if pixels <= limit:
        return image
    scale = (limit / pixels) ** 0.5
    return image.resize((max(28, int(image.width * scale)), max(28, int(image.height * scale))))


class VisionModel:
    def __init__(self):
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        elif torch.backends.mps.is_available():
            dtype = torch.float16
        else:
            dtype = torch.float32
        # min_pixels/max_pixels are deprecated from transformers 5.22 but still honoured by the pinned
        # version; they keep each image within the T4 memory budget. Re-test before upgrading past 5.22.
        warnings.filterwarnings("ignore", message=r"Passing `min_pixels` and `max_pixels`", category=FutureWarning)
        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            min_pixels=256 * 28 * 28,
            max_pixels=1024 * 28 * 28,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            # Memory-efficient attention; the T4 has no FlashAttention 2.
            attn_implementation="sdpa",
            # The whole model on one GPU: the lab allows a single 16 GB GPU.
            device_map={"": 0} if torch.cuda.is_available() else "auto",
        )
        self.model.eval()

    def generate(self, prompt, images=(), max_new_tokens=250, patches=None):
        content = [
            {"type": "image", "image": fit(Image.open(Path(path)).convert("RGB"), patches) if patches
             else Image.open(Path(path)).convert("RGB")}
            for path in images
        ]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)
        try:
            with torch.inference_mode():
                output_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            answer_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            return self.processor.batch_decode(answer_ids, skip_special_tokens=True)[0].strip()
        finally:
            # Release activations so one long prompt does not leave the next question short of memory.
            del inputs
            free_gpu()
