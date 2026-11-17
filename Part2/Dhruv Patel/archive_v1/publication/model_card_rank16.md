---
language: en
license: other
license_name: upstream-terms-and-research-restrictions
license_link: LICENSE.md
base_model: stable-diffusion-v1-5/stable-diffusion-v1-5
base_model_relation: adapter
library_name: diffusers
pipeline_tag: text-to-image
datasets:
- reach-vb/pokemon-blip-captions
tags:
- lora
- stable-diffusion
- pokemon
- research
---
# DATA266 Pokémon LoRA, rank 16

Independent Part2 implementation by Dhruv Patel with help from an AI coding assistant, for SJSU DATA266 Lab2 Team28. This is a UNet LoRA adapter, not a full Stable Diffusion model. Both ranks were trained and evaluated under the same budget; no teammate results are presented as ours.

## Base and data
- Base SD1.5 revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
- Dataset `reach-vb/pokemon-blip-captions`, revision `3790f29981f74ca26bf11662048342e19c5b615e`.
- 833 readable images, zero corrupt/exact-pixel duplicates found. Related artwork grouped by a conservative perceptual-hash heuristic before a fixed seed266 split:749train/84test. Near-duplicate detection is not perfect. Test images were excluded from training caches.
- BLIP captions can be wrong; mostly isolated cartoon creatures bias the data and limit composition/background generalization.

## Training
Rank/alpha 16/16; 3,188,736 trainable parameters;1500optimizer updates; batch4; learning rate0.0001;100warmup updates; AdamW; seed266;512px bicubic center-fit; no image flips. Frozen VAE posterior mean/std and CLIP embeddings cached for speed; fresh posterior latent samples used each step. UNet attention projections only. See experiment_config.json.

A100-SXM4-40GB, fp16, gradient checkpointing. Measured loop time **510.099seconds** (0.141694GPU-hours), including checkpoints but excluding one-time cache construction and model loading. Peak allocated memory **2.818GiB**. A15GiB PyTorch allocation cap was used; actual execution on a16GB GPU has not yet been verified. Full optimizer/scheduler/scaler/RNG recovery checkpoints are kept on Drive, not duplicated here.

## Evaluation
20prompts committed locally before training:10held-out captions,5out-of-domain,5compositional. Same DDIM30steps, guidance7.5,512px, seeds0/1 for base/rank4/rank16:40images each,120total.

| Model | KID ↓ | CLIP score ↑ | LPIPS | Safety-filter flags |
|---|---:|---:|---:|---:|
| Base SD1.5 | 0.064831 ± 0.008320 | 33.2198 | 0.841180 | 0 |
| LoRA rank4 | 0.042548 ± 0.006309 | 31.9753 | 0.792436 | 1 |
| LoRA rank16 | 0.038084 ± 0.005702 | 32.2778 | 0.772825 | 0 |

KID: standard Inception2048 polynomial MMD,50subsets of20,20domain outputs/model vs84test images. The displayed spread is subset standard deviation, **not a confidence interval**; small-sample KID is noisy and does not establish rank16's statistical superiority. CLIP score=100*max(0,cosine) using pinned CLIP ViT-B/32. LPIPS is AlexNet distance between the two seeds, averaged over20prompts; larger is more diversity, not automatically better quality.

Rank16 is the provisional preferred adapter because it has lower KID and slightly higher CLIP than rank4. Both adapters lose some prompt alignment/diversity vs base. Final selection and the required real3-rater blinded25-pair human study remain pending. **No human ratings are fabricated or claimed complete.**

## Safety, memorization and failures
StableDiffusionSafetyChecker enabled during all image generation. One rank4 compositional output was flagged, returned black, and retained rather than resampled. A filter flag alone is not independent proof of unsafe content. Composition (counts/left-right/object attributes) can fail. Ten predetermined domain outputs per adapter were compared to all749train images by CLIP; closest pairs share character colours/style with different shapes/poses in the reviewed examples. This is **not proof that the model never memorizes**. Do not use for safety-critical or deceptive content.

## Use
```python
import torch
from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    torch_dtype=torch.float16,
    variant="fp16",
).to("cuda")
pipe.load_lora_weights("dhruv1672/data266-pokemon-lora-r16")
image = pipe("a small blue cartoon creature with yellow feet").images[0]
```

## Artifacts and provenance
- [All120evaluation images and metadata](https://huggingface.co/datasets/dhruv1672/data266-pokemon-generations).
- [Other adapter](https://huggingface.co/dhruv1672/data266-pokemon-lora-r4).
- Local preregistration commit `52d9ceac3bb3dfedb75696f5ef0f7ac853654fc5`; final-budget commit `2099cdc`; evaluation source commit `87ef886`. These are local working-history commits, not a claim they have been pushed to the team GitHub repo.
- Source and executed notebooks under `Part2/Dhruv Patel/`; full measured outputs remain backed up on Drive.

## License
Non-commercial educational/research use only, subject to all upstream terms and character rights. See [LICENSE.md](LICENSE.md). We do not claim unrestricted rights to Pokémon assets or a consolidated commercial license.
