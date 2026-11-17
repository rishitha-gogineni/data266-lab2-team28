# AI usage, Part 2 (Dhruv Patel)

Drafted from this folder's README, notebooks and configs to match the declarations in
`Part1/Dhruv Patel/AI_USAGE.md` and `Part3/Dhruv Patel/AI_USAGE.md`, which had no Part 2
counterpart. Dhruv to confirm or correct.

An AI coding assistant was used for: the config-driven structure of the run, the data cleaning and
the grouped seed-266 split, the training loop and its scheduler, EMA, min-SNR loss weighting and
caption dropout, the sweep and selection logic, the metric implementations (KID, CLIP, LPIPS), the
safety and memorization checks, the failure-mode selection, the figures, the Hugging Face release
code, and the separate audit notebook that re-checks the saved run. Dhruv chose the dataset, the
sweep design and the preregistered selection rule, set the budget, and reviewed and ran everything.

Training and generation use local open-weight models only: Stable Diffusion 1.5 with LoRA adapters
trained here, and `openai/clip-vit-base-patch32` for the CLIP and memorization measurements. No
hosted inference API is called by this code.

Every number in `results/` and in the notebook outputs was produced by running the pipeline. None
was written or edited by hand. The human evaluation is filled in by the three raters themselves,
two team members and one person outside the team.

One correction during the run was found by reading the saved outputs rather than by the code
reporting it: images blacked out by the safety checker were still being scored, which had
distorted the earlier ranking. The `v2.1` release scores unflagged images only and reports the
flag counts.
