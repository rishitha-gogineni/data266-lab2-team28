# Part 2 architecture

```mermaid
flowchart LR
    A[Captioned image dataset] --> B[Drop unreadable and duplicate images]
    B --> C[90/10 split, seed 266]
    C --> D[Train split, 512x512]
    C --> E[Test split, held out]
    E --> P[10 in-domain prompts]
    P --> Q[20 fixed prompts]
    F[5 out-of-domain] --> Q
    G[5 compositional] --> Q
    D --> H[LoRA run 1, rank 4]
    D --> I[LoRA run 2, rank 32]
    J[Stable Diffusion 1.5] --> H
    J --> I
    J --> K[Base model, the comparison]
    Q --> L[2 seeds, fixed sampler]
    H --> L
    I --> L
    K --> L
    L --> M[120 images]
    M --> N[KID vs test images, CLIP score]
    M --> O[LPIPS between seeds]
    M --> R[NSFW check, memorization check]
    M --> S[25 blinded pairs for human raters]
    H --> T[GPU-hours, peak memory]
    I --> T
```

## Why it is shaped this way

Duplicates are found by perceptual hash, not byte comparison. A re-encoded copy of the same
picture has different bytes but the same content, and training on it twice teaches nothing while
inflating the epoch count. A 64-bit difference hash catches those.

The test split is used for two different things, and never for training. It supplies the
in-domain prompts and the real images that KID is measured against. Drawing prompts from captions
the model has seen would measure memorization rather than generalization.

The prompts are fixed before training. The lab requires it and checks the Git timestamp. It
also stops the evaluation drifting toward whatever the model happens to do well.

Only the attention projections get adapters. `to_q`, `to_k`, `to_v` and `to_out.0` are where
Hu et al. report most of the benefit for the parameter cost, and leaving the rest frozen is what
kept peak memory under 4.5 GB on a 16 GB T4.

Both runs change one variable. Same data, same step budget, same learning rate, same batch
size, same precision; rank alone differs. Any difference in the results table is attributable.

The sampler is fixed across models. Same seeds, same step count, same guidance scale, so the
side-by-side grids differ because of the fine-tuning and nothing else.

## How the design meets each measurement

- KID needs real images the model never trained on, which is why the test split is held back
  rather than used for validation during training.
- CLIP score compares each prompt with the image made from it, so prompt alignment is measured
  per image rather than as an aggregate impression.
- Diversity is the LPIPS distance between the two seeds of one prompt. A model that has
  collapsed produces near-identical images from different seeds, and this number falls.
- Efficiency is GPU-hours per run with peak memory, both recorded by the training loop itself
  rather than read off a clock afterwards.
- Human evaluation is blinded because an unblinded rater knows which image is the fine-tuned
  one and will tend to prefer it. Sides are randomized per pair and the key is kept separately.

## What actually happened

The dataset is small and stylistically narrow, and the adapter did impose its style on
out-of-domain prompts, which is the first failure mode in section 7 of the evaluation
notebook. Composition was worse: the captions average 8.9 words and rarely describe how
subjects relate, so prompts naming several characters came back with the wrong count and no
arrangement.

KID proved noisy at this sample size, and the safety checker made it worse by blocking a
different number of images per model (0, 5 and 8 of 40). Section 8 recomputes KID over the 12
in-domain pairs that survived in all three models. The ordering held.

Both runs trained on a Colab Tesla T4 at float16, peaking at 4.38 GB and 4.47 GB, well inside
the card. Rank 32 cost no more wall-clock time than rank 4 (2.301 against 2.369 GPU-hours),
so at this scale the rank choice is not what the budget is spent on.
