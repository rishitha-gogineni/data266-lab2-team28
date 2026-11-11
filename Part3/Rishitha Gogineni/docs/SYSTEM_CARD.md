# Part 3 system card

**Purpose.** This is a course project for image captioning, visual questions, style changes, targeted edits, and anime-style generation using the Part 2 LoRA. It is a demonstration system, not a production image-editing service.

**Components.** Qwen2.5-VL-3B describes the input and gives a second judgment after generation. Stable Diffusion 1.5 handles style changes; InstructPix2Pix handles edits; the Part 2 Rank 32 LoRA is used for domain-style requests. CLIP scores prompt-image similarity. A typed shared state and a five-agent orchestrator record decisions and timings.

**Checks.** The Planner can refuse requests for sexual content, graphic injuries, and deceptive edits of real people. The diffusion pipelines use safety checkers. With critique enabled, the finished image is also checked by the vision model. Text visible in an input image is kept as data rather than copied into a generation instruction. The system allows at most two revisions.

**Measured behavior.** In the saved 41-request experiment, 8/15 main scenarios passed with critique and 7/15 without. The median request time was 23.26 seconds with critique and 11.99 seconds without. The required 10 red-team cases had a 9/10 rubric pass rate. The two saved reviewer sheets agree on all their 26 common cases; the baseline ratings were reviewed separately after an AI-assisted first draft. These results belong to the earlier recorded source version, not the later Gradio corrections.

**Limitations.** Captions may omit or invent objects. Editing can change parts of an image that should stay the same. CLIP does not reliably measure whether a requested style is visually good, and the critic sometimes revises without improving the image. The original critic-agreement result was also affected by a revision-limit bug. Safety checks cannot catch every harmful or deceptive request, and disabling critique removes the last visual safety judgment. The system should not be used for high-stakes decisions, identity claims, or edits involving someone without appropriate permission.

**Privacy and access.** The Gradio demo can create a temporary public link. Do not upload personal or confidential images to a public demo. New request traces and images are written to the configured build folder. The LoRA and base models are downloaded from Hugging Face; model availability and GPU memory are required for full inference.
