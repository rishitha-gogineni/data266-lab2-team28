"""Fine-tune Stable Diffusion 1.5 on the prepared dataset with LoRA.

A compact latent diffusion training loop: encode an image to latents with the frozen VAE, add
noise at a random timestep, ask the UNet to predict that noise given the caption embedding, and
take the mean squared error. Only the LoRA adapters on the UNet attention projections are
trained; the VAE, the text encoder and the UNet's own weights stay frozen.

    python -m part2.train --rank 4  --steps 4000 --name run1
    python -m part2.train --rank 32 --steps 4000 --name run2

Both runs must use the same data and the same step budget, so `--steps` is chosen once from the
calibration run and then left alone. Everything the results table needs is printed at the end.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
SEED = 266
BASE_MODEL = os.environ.get("BASE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
# Latents are scaled so their variance is roughly one, as the latent diffusion paper describes.
LATENT_SCALE = 0.18215


def captioned_images(folder):
    """(path, caption) for every row of an image folder written by part2.data."""
    rows = []
    for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            rows.append((folder / record["file_name"], record["text"]))
    return rows


def build_dataset(folder, tokenizer, resolution, flip=True):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    rows = captioned_images(folder)

    class Captioned(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            path, caption = rows[index]
            image = Image.open(path).convert("RGB")
            if image.size != (resolution, resolution):
                image = image.resize((resolution, resolution), Image.LANCZOS)
            if flip and random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            # The VAE expects values in [-1, 1].
            pixels = torch.from_numpy(
                __import__("numpy").asarray(image, dtype="float32") / 127.5 - 1.0)
            tokens = tokenizer(caption, padding="max_length", truncation=True,
                               max_length=tokenizer.model_max_length, return_tensors="pt")
            return {"pixels": pixels.permute(2, 0, 1), "input_ids": tokens.input_ids[0]}

    return Captioned()


def checkpoint_config(rank, learning_rate, batch_size, accumulate, resolution, steps, train_size):
    """Refuse to resume a checkpoint from a different experiment."""
    return {"rank": rank, "learning_rate": learning_rate, "batch_size": batch_size,
            "accumulate": accumulate, "resolution": resolution, "steps": steps,
            "train_size": train_size, "base_model": BASE_MODEL, "seed": SEED}


def save_checkpoint(folder, unet, optimizer, scaler, step, elapsed, config, peak_bytes=0):
    """Write a complete step-specific checkpoint, then mark it ready atomically.

    A Colab disconnect during a save must never destroy the previous working checkpoint.
    We retain the two most recent complete checkpoints.
    """
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"step_{step:07d}"
    pending = folder / f".step_{step:07d}.incomplete"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir(parents=True)
    try:
        unet.save_pretrained(pending / "adapter", safe_serialization=True)
        torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "elapsed": elapsed, "config": config,
                    "peak_bytes": peak_bytes}, pending / "state.pt")
        (pending / "COMPLETE").write_text(str(step), encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
        pending.rename(final)
    except BaseException:
        if pending.exists():
            shutil.rmtree(pending)
        raise
    complete = sorted(x for x in folder.glob("step_*")
                      if (x / "COMPLETE").exists() and (x / "state.pt").exists())
    for old in complete[:-2]:
        shutil.rmtree(old)
    print(f"  saved checkpoint at step {step}: {final}", flush=True)


def load_checkpoint(folder, unet, optimizer, scaler, expected_config):
    """Restore weights into the existing PEFT adapter, without adding a second adapter."""
    import torch
    from peft.utils.save_and_load import set_peft_model_state_dict
    from safetensors.torch import load_file

    choices = sorted((p for p in folder.glob("step_*")
                      if (p / "COMPLETE").exists() and (p / "state.pt").exists()),
                     reverse=True)
    if not choices:
        return 0, 0.0, 0
    latest = choices[0]
    state = torch.load(latest / "state.pt", map_location="cpu", weights_only=True)
    if state["config"] != expected_config:
        raise ValueError(f"Saved checkpoint configuration does not match this run: {latest}. "
                         "Use a different --name or --restart instead of mixing experiments.")
    adapter_file = latest / "adapter" / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"Adapter weights missing from {latest}")
    weights = load_file(str(adapter_file), device="cpu")
    set_peft_model_state_dict(unet, weights, adapter_name="default")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    print(f"  resumed {latest.name}, already trained {state['step']} steps", flush=True)
    return state["step"], state["elapsed"], state.get("peak_bytes", 0)


def train(rank, steps, name, learning_rate=1e-4, batch_size=1, accumulate=4, resolution=512,
          alpha=None, checkpoint=True, checkpoint_every=100, resume=True):
    if steps <= 0 or accumulate <= 0 or batch_size <= 0:
        raise ValueError("steps, batch_size, and accumulate must be positive")
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import CLIPTextModel, CLIPTokenizer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print({"base_model": BASE_MODEL, "device": device,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}, flush=True)

    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", torch_dtype=torch.float32)
    scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    for module in (text_encoder, vae):
        module.requires_grad_(False)
        module.to(device)
    unet.requires_grad_(False)
    if checkpoint:
        unet.enable_gradient_checkpointing()

    # LoRA on the attention projections, which is where Hu et al. report most of the benefit.
    unet = get_peft_model(unet, LoraConfig(
        r=rank, lora_alpha=alpha or rank,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.0, bias="none"))
    unet.to(device)

    trainable = [p for p in unet.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    total_count = sum(p.numel() for p in unet.parameters())

    dataset = build_dataset(BUILD / "data" / "train", tokenizer, resolution)
    if len(dataset) < batch_size:
        raise ValueError("Training dataset is smaller than the batch size")
    loader = DataLoader(dataset,
                        batch_size=batch_size, shuffle=True,
                        num_workers=0,  # Windows spawns rather than forks; workers tend to hang.
                        drop_last=True)
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    # torch.amp.GradScaler arrived in 2.3; fall back for anything older.
    try:
        scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)

    checkpoint_dir = BUILD / "models" / f"{name}_checkpoint"
    config = checkpoint_config(rank, learning_rate, batch_size, accumulate,
                               resolution, steps, len(dataset))
    if not resume and checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    step, already_spent, earlier_peak = 0, 0.0, 0
    if resume:
        step, already_spent, earlier_peak = load_checkpoint(
            checkpoint_dir, unet, optimizer, scaler, config)
        if step >= steps:
            print(f"  {name} already reached {step} of {steps} steps; nothing to do", flush=True)
            summary_path = BUILD / "models" / f"{name}_summary.json"
            if summary_path.exists():
                return json.loads(summary_path.read_text(encoding="utf-8"))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses, batches = [], iter(loader)
    unet.train()
    if step >= steps and not (BUILD / "models" / name).exists():
        print("  training already finished; recovering final adapter from checkpoint", flush=True)
    while step < steps:
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        for _ in range(accumulate):
            try:
                batch = next(batches)
            except StopIteration:
                batches = iter(loader)
                batch = next(batches)
            pixels = batch["pixels"].to(device, dtype=dtype)
            input_ids = batch["input_ids"].to(device)
            with torch.no_grad():
                latents = vae.encode(pixels).latent_dist.sample() * LATENT_SCALE
                encoded = text_encoder(input_ids)[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device=device).long()
            noisy = scheduler.add_noise(latents, noise, timesteps)
            with torch.autocast(device, dtype=dtype, enabled=dtype == torch.float16):
                predicted = unet(noisy.float(), timesteps, encoder_hidden_states=encoded.float()).sample
                loss = torch.nn.functional.mse_loss(predicted.float(), noise.float()) / accumulate
            scaler.scale(loss).backward()
            accumulated += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        losses.append(accumulated)
        if step % 50 == 0 or step == 1:
            recent = sum(losses[-50:]) / len(losses[-50:])
            this_session = time.perf_counter() - started
            done_here = step - (step - len(losses))
            print(f"  step {step}/{steps}  loss {recent:.4f}  "
                  f"{done_here / this_session:.2f} steps/s  "
                  f"{(already_spent + this_session) / 60:.1f} min total", flush=True)
        if checkpoint_every and step % checkpoint_every == 0 and step < steps:
            this_peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
            save_checkpoint(checkpoint_dir, unet, optimizer, scaler, step,
                            already_spent + time.perf_counter() - started,
                            config, max(earlier_peak, this_peak))

    seconds = already_spent + (time.perf_counter() - started)
    peak_bytes = max(earlier_peak,
                     torch.cuda.max_memory_allocated() if device == "cuda" else 0)
    peak = peak_bytes / 1e9
    output = BUILD / "models" / name
    output.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(output, safe_serialization=True)

    summary = {
        "run": name,
        "base_model": BASE_MODEL,
        "lora_rank": rank,
        "lora_alpha": alpha or rank,
        "trainable_parameters": trainable_count,
        "total_unet_parameters": total_count,
        "trainable_percent": round(100 * trainable_count / total_count, 3),
        "learning_rate": learning_rate,
        "steps": steps,
        "batch_size": batch_size,
        "gradient_accumulation": accumulate,
        "effective_batch_size": batch_size * accumulate,
        "images_seen": steps * batch_size * accumulate,
        "epochs": round(steps * batch_size * accumulate / len(captioned_images(BUILD / "data" / "train")), 2),
        "resolution": resolution,
        "precision": str(dtype).replace("torch.", ""),
        "gradient_checkpointing": checkpoint,
        "peak_gpu_gb": round(peak, 2),
        "training_seconds": round(seconds, 1),
        "gpu_hours": round(seconds / 3600, 3),
        "resumed": already_spent > 0,
        "final_loss": round(sum(losses[-50:]) / len(losses[-50:]), 4) if losses else None,
        "resume_note": "Data-loader shuffle order restarts at the beginning of the resumed session; "
                       "resumption is not bitwise identical to an uninterrupted run.",
        "seed": SEED,
    }
    (BUILD / "models" / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="disable gradient checkpointing, which costs memory")
    parser.add_argument("--checkpoint-every", type=int, default=100,
                        help="save a resumable checkpoint this often; 0 disables it")
    parser.add_argument("--restart", action="store_true",
                        help="ignore any saved checkpoint and start from step 0")
    args = parser.parse_args()
    train(args.rank, args.steps, args.name, args.learning_rate, args.batch_size,
          args.accumulate, checkpoint=not args.no_checkpoint,
          checkpoint_every=args.checkpoint_every, resume=not args.restart)
