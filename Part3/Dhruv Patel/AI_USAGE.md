# AI usage, Part 3 (Dhruv Patel)

An AI coding assistant was used for: reading the assignment and the teammate's Part 3 reference, drafting the architecture, writing and debugging the notebook code, writing the test fixtures and rubrics, setting up the environment, the live Gradio test and the audit notebook.

The application itself only uses local open-weight models: Qwen/Qwen3-VL-4B-Instruct, Stable Diffusion 1.5, openai/clip-vit-base-patch32 and our Part 2 adapter dhruv1672/data266-pokemon-lora (tag v2.1). No hosted inference API is called.

Every output, trace and number in `results/` was produced by running the pipeline. None was written or edited by hand. The automated rubric judgements are labelled as automated estimates, and the human ratings are filled in by the team members themselves.
