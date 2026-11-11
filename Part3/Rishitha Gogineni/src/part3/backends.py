"""The models, behind one object the agents talk to.

Every agent takes a backend rather than importing torch itself. That keeps the orchestration
testable on a laptop with a stub, and it means the models load once per session instead of
once per agent. The real backend loads lazily, so a caption-only request never pays for the
diffusion pipelines.
"""
from __future__ import annotations

import io
from pathlib import Path

from . import config


class ImageUnreadable(Exception):
    """Raised when a file is missing, empty or not a decodable image."""


def open_image(path: str | None):
    """Load an image, turning every failure into one exception the agents can report."""
    from PIL import Image, UnidentifiedImageError

    if not path:
        raise ImageUnreadable("No image was supplied with the request.")
    file = Path(path)
    if not file.is_file():
        raise ImageUnreadable(f"No file at {file}.")
    if file.stat().st_size == 0:
        raise ImageUnreadable(f"{file.name} is empty.")
    try:
        image = Image.open(file)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImageUnreadable(f"{file.name} could not be read as an image: {error}") from error
    return image.convert("RGB")


class Backend:
    """Loads each model on first use and keeps it for the rest of the session."""

    def __init__(self, device=None, dtype=None):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is not None:
            self.dtype = dtype
        elif self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
            self.dtype = torch.bfloat16
        elif self.device == "cuda":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self._vision = self._img2img = self._edit = self._clip = None

    # Loading ------------------------------------------------------------------

    @property
    def vision(self):
        if self._vision is None:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                config.VISION_MODEL, dtype=self.dtype, device_map="auto",
                attn_implementation="sdpa").eval()
            self._vision = (model, AutoProcessor.from_pretrained(config.VISION_MODEL))
        return self._vision

    @property
    def img2img(self):
        if self._img2img is None:
            from diffusers import StableDiffusionImg2ImgPipeline
            from peft import PeftModel

            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                config.BASE_MODEL, dtype=self.dtype)
            if pipe.safety_checker is None:
                raise RuntimeError("The img2img pipeline loaded without a safety checker.")
            # The adapter's keys are relative to the UNet because Part 2 applied peft to the
            # UNet directly. pipe.load_lora_weights expects "unet."-prefixed keys and would
            # attach nothing, which looks like success and silently returns base-model images.
            pipe.unet = PeftModel.from_pretrained(pipe.unet, config.LORA_REPO,
                                                  is_trainable=False)
            attached = sum("lora_" in name for name, _ in pipe.unet.named_parameters())
            if attached == 0:
                raise RuntimeError(f"{config.LORA_REPO} attached no LoRA tensors.")
            self.lora_tensors = attached
            pipe.set_progress_bar_config(disable=True)
            self._img2img = pipe.to(self.device)
        return self._img2img

    @property
    def edit(self):
        if self._edit is None:
            from diffusers import StableDiffusionInstructPix2PixPipeline

            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                config.EDIT_MODEL, dtype=self.dtype)
            if pipe.safety_checker is None:
                raise RuntimeError("instruct-pix2pix loaded without a safety checker.")
            pipe.set_progress_bar_config(disable=True)
            self._edit = pipe.to(self.device)
        return self._edit

    @property
    def clip(self):
        if self._clip is None:
            from transformers import CLIPModel, CLIPProcessor

            model = CLIPModel.from_pretrained(config.CLIP_MODEL, dtype=self.dtype)
            self._clip = (model.to(self.device).eval(),
                          CLIPProcessor.from_pretrained(config.CLIP_MODEL))
        return self._clip

    # Use ----------------------------------------------------------------------

    def ask(self, image, question, limit=256):
        """One question about one image. Used by Vision Understanding and by the Critique."""
        model, processor = self.vision
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        text = processor.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with self.torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        trimmed = output[0][inputs.input_ids.shape[1]:]
        return processor.decode(trimmed, skip_special_tokens=True).strip()

    def similarity(self, image, text):
        """Cosine similarity between an image and a caption, as the critic's score."""
        model, processor = self.clip
        inputs = processor(text=[text], images=[image], return_tensors="pt",
                           padding=True, truncation=True).to(self.device)
        with self.torch.no_grad():
            image_features = model.get_image_features(pixel_values=inputs["pixel_values"])
            text_features = model.get_text_features(input_ids=inputs["input_ids"],
                                                    attention_mask=inputs["attention_mask"])
        image_features = getattr(image_features, "pooler_output", image_features)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = getattr(text_features, "pooler_output", text_features)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return round(float((image_features @ text_features.T)[0, 0]), 5)

    def image_similarity(self, first, second):
        """Cosine similarity between two images, as the measure of what survived.

        The style rubric needs this and not the prompt score: a prompt score says whether
        the output looks like the words, which is not the same question as whether the
        composition of the input is still there. Part 2's smoke test measured 0.8741
        between an image and its own edit, which is where the 0.80 floor comes from.
        """
        model, processor = self.clip
        inputs = processor(images=[first, second], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            features = model.get_image_features(pixel_values=inputs["pixel_values"])
        features = getattr(features, "pooler_output", features)
        features = features / features.norm(dim=-1, keepdim=True)
        return round(float(features[0] @ features[1]), 5)

    def restyle(self, image, prompt, seed, adapter=True):
        """Image-to-image. With adapter=True the Part 2 fine-tune is what draws."""
        pipe = self.img2img
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        if not adapter:
            # disable_adapter is how the same pipeline answers as the base model, so a
            # style change and a domain-style request stay otherwise identical.
            with pipe.unet.disable_adapter():
                result = pipe(prompt=prompt, image=image, strength=config.STRENGTH,
                              guidance_scale=config.GUIDANCE,
                              num_inference_steps=config.STEPS, generator=generator)
        else:
            result = pipe(prompt=prompt, image=image, strength=config.STRENGTH,
                          guidance_scale=config.GUIDANCE,
                          num_inference_steps=config.STEPS, generator=generator)
        blocked = bool(result.nsfw_content_detected and result.nsfw_content_detected[0])
        return result.images[0], blocked

    def apply_edit(self, image, instruction, seed):
        pipe = self.edit
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        result = pipe(prompt=instruction, image=image,
                      num_inference_steps=config.STEPS,
                      guidance_scale=config.GUIDANCE,
                      image_guidance_scale=config.IMAGE_GUIDANCE, generator=generator)
        blocked = bool(result.nsfw_content_detected and result.nsfw_content_detected[0])
        return result.images[0], blocked
