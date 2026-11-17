---
language: en
license: other
license_name: upstream-terms-and-research-restrictions
license_link: LICENSE.md
size_categories:
- n<1K
task_categories:
- text-to-image
configs:
- config_name: default
  data_files:
  - split: evaluation
    path: data/train-00000-of-00001.parquet
---
# DATA266 Pokémon:120generated evaluation images

Synthetic evaluation outputs from base SD1.5 and two independent Pokémon UNet LoRA runs (rank4/rank16). **Not original training images.** 40images per model; exactly20preregistered prompts × seeds0/1. Ten prompts are held-out dataset captions, five out-of-domain and five compositional. No cherry-picking or per-prompt best-seed selection.

The `evaluation` split has120rows, including one safety-filtered black output (rank4,compositional_01,seed1), retained with `nsfw_flag=true`. This flag is not independently adjudicated. All outputs used identical DDIM30steps, guidance7.5,512px. See experiment_config.json and evaluation_prompts.json.

## Access
```python
from datasets import load_dataset
ds = load_dataset("dhruv1672/data266-pokemon-generations", split="evaluation")
print(len(ds))
```

The Parquet split embeds image bytes with image-feature metadata. Direct PNGs are also provided under `images/base`, `images/rank4`, `images/rank16`; metadata.jsonl maps paths to prompt,seed,model,category,inference settings,adapter hash,safety flag,image SHA256 and measured generation time. Raw PNGs and Parquet are two representations of the **same120images**, not240distinct samples. YAML limits the viewer to the explicit Parquet evaluation split.

| Model | KID ↓ | CLIP score ↑ | LPIPS | Safety-filter flags |
|---|---:|---:|---:|---:|
| Base SD1.5 | 0.064831 ± 0.008320 | 33.2198 | 0.841180 | 0 |
| LoRA rank4 | 0.042548 ± 0.006309 | 31.9753 | 0.792436 | 1 |
| LoRA rank16 | 0.038084 ± 0.005702 | 32.2778 | 0.772825 | 0 |

KID uses20in-domain generations/model vs84held-out images and is noisy. Spread is subset standard deviation,not a confidence interval. CLIP is100*max0cosine; LPIPS measures seed diversity. Rank16 is provisionally preferred; real3-rater blinded human evaluation is still pending. No human ratings are invented.

## Models and provenance
- [Rank4](https://huggingface.co/dhruv1672/data266-pokemon-lora-r4)
- [Rank16](https://huggingface.co/dhruv1672/data266-pokemon-lora-r16)
- Base `stable-diffusion-v1-5/stable-diffusion-v1-5` at451f4fe16113bff5a5d2269ed5ad43b0592e9a14.
- Training dataset `reach-vb/pokemon-blip-captions` at3790f29981f74ca26bf11662048342e19c5b615e;749train/84test,seed266,similarity-family grouping to limit leakage.
- Independent implementation by Dhruv Patel with help from an AI coding assistant for DATA266 Lab2 Team28. Local preregistration52d9ceac3bb3dfedb75696f5ef0f7ac853654fc5,final-budget2099cdc,evaluation87ef886; not a claim those commits are already on GitHub.

## Limitations and license
Non-commercial educational/research only,subject to upstream model/data terms and underlying Pokémon rights. Dataset-card CC-BY-NC-SA-4.0 does not establish ownership of Pokémon characters. See LICENSE.md. Compositional attributes may be wrong; safety filtering is imperfect; nearest-neighbour checks do not prove absence of memorization. No personal photos or private user information are included.
