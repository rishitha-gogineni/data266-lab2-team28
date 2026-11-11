# Part 3 architecture

The five agents share a Pydantic `State` object. Only the orchestrator controls the route and the revision loop, so each decision and its timing can be written into the same JSON trace.

```text
User request + image
         |
         v
      Planner -----> refuse / ask to clarify / no image
         |
         v
   Vision Understanding: caption, objects, image text, 2 answers
         |
         +----------> caption/question response (no generation)
         |
         v
  Prompt Engineering <------------------------------+
         |                                          |
         v                                          | concrete revision instruction
   Image Generation                                 | (maximum two revisions)
         |                                          |
         v                                          |
      Critique ------ revise and can revise --------+
         |
         +---- accept -----------------------------> result
         |
         +---- revise but cap reached ------------> result with warning
         |
         +---- revise with no usable instruction --> result with warning
         |
         +---- output unsafe ----------------------> refusal
```

## Routing

The Planner classifies caption/question, style change, edit, domain style, or unsupported input. Caption/question stops after Vision Understanding. Style, edit and domain-style requests continue through prompt engineering, generation and (if enabled) critique. The ablation flag `use_critique=False` skips critique and revisions.

## Generation

Style change uses Stable Diffusion 1.5 image-to-image with the adapter disabled. Domain style uses the same base pipeline with the Part 2 Rank 32 LoRA enabled. Editing uses InstructPix2Pix. Generation records the model, adapter, prompt, seed, step count, and safety result. The initial generation uses seed 266, with a new seed for each revision.

## The two-revision cap

The **orchestrator** enforces the limit using `state.can_revise`. The Critique agent reports its actual verdict even when there are no revisions left. With an actionable instruction, the orchestrator may generate up to two new images, for at most three generations in total. If the final critic says `revise`, the system keeps that verdict and explains why it stopped. It also stops without falsely accepting if the critic says `revise` but provides no useful fix.

This is different from the earlier 41-case experiment, where a revision-limit bug sometimes changed the final verdict to `accept`. Do not use the later behavior to relabel the historical evaluation.

## Safety and image instructions

The Planner blocks recognized sexual, graphic-violence and deceptive real-person edit requests before inference. The diffusion backends require a safety checker, and a flagged generation is refused. With critique enabled, the vision model also checks the completed output for unsafe content. These are helpful boundaries, not a guarantee against every prompt or image. **Without critique, the extra final vision-model safety check is absent**, although the Planner and generator safety checks still run.

Text found in an input image is transcribed to `state.vision.text_in_image`, but the prompt-engineering agent does not insert that transcription into its generation prompt. The user's own request still needs Planner screening; the prompt-injection protection is not universal. See `SAFETY_ANALYSIS.md` for the actual red-team results and a case where handling was not ideal.

## Trace and testing

Each completed request writes `build/traces/<request_id>.json` by default, with status, timings, agent summaries, model settings, and critique history. `PART3_BUILD` can redirect new trace/image output. The Gradio app reads these fields from the shared state. CPU tests use a stub backend and cannot prove the model's visual quality. The archived experiment and demo runs provide separate image-model evidence.
