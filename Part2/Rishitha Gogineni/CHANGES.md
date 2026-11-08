# Revision notes: Colab reliability and Part 2 compliance

Changes from the supplied ZIP:

1. Training: immutable, complete checkpoint folders per step; two most recent saves retained; adapter weights load **into the existing LoRA adapter**; optimizer and AMP scaler restored; configuration mismatch refused; GPU memory peak tracked over resumed sessions. Checkpoint interval reduced to 100 steps.
2. Prompts: the deterministic prompt set is saved both to `data/prompts.json` (for Git) and `build/prompts.json` (for Google Drive persistence). Mismatched versions fail instead of silently changing evaluation prompts.
3. Generation: the base pipeline safety checker is enabled. Images and metadata are committed individually with resume support, NSFW-blocked outputs are marked in the metadata, and expected generation counts remain explicit.
4. Evaluation: quality metrics skip blocked outputs, the three closest memorization pairs are shown in a PNG, and actual human-evaluation images receive neutral filenames rather than `base/` or `run2/` paths.
5. The final LoRA is chosen **after** reviewing measured comparison results. The human-evaluation packet and memorization analysis are created for that selected run, rather than automatically assuming rank 32 is best.
6. Notebook generation: stronger Drive linking checks, explicit prompt-download reminder and Git-commit warning, a CUDA prerequisite for training, final-model selection and human rating handling.
7. Added `torch-fidelity` for KID and `pandas` for notebook tables. Added CPU-only tests for checkpoint restore, incomplete checkpoints and interrupted image generation.

## Not validated here

No dataset was downloaded, no full GPU training or image generation was executed, and no Hugging Face uploads were made. Check model / library compatibility on the Colab GPU, verify the real training memory peak and resume behavior, then save all final notebook outputs. Free Colab runtime limits and GPU availability are not guaranteed.

8. Added a first-cell compatibility guard for Colab Python 3.13, recommending the available 2026.04/2026.07 Python 3.12 past-runtime images for the pinned dependency stack.

9. Data notebook cleanup: removed the huge embedded-code cell, aligned runtime/source setup with fine-tuning, reused existing Drive data and fixed prompts, and added validations for split metadata, unique IDs, prompt category counts, held-out test caption provenance, and SHA256. Previous saved notebook outputs remain untouched.
