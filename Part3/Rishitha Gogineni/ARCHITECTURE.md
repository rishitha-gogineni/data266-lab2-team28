# Part 3 architecture

The five agents share one pydantic `State`. Only the orchestrator decides the route and
runs the revision loop, so every decision and its timing land in the same JSON trace.

```text
User request + image
         |
         v
      Planner -----> refuse / ask to clarify / no image
         |
         v
   Vision Understanding: caption, objects, image text, 2 answers
         |
         +----------> caption or question answer (no generation)
         |
         v
  Prompt Engineering <------------------------------+
         |                                          |
         v                                          | concrete revision instruction
   Image Generation                                 | (at most two revisions)
         |                                          |
         v                                          |
      Critique ------ revise, and revisions left ---+
         |
         +---- accept -----------------------------> result
         |
         +---- revise but cap reached -------------> result with warning
         |
         +---- revise with no usable instruction --> result with warning
         |
         +---- output unsafe ----------------------> refusal
```

## Routing

The Planner picks one of caption or question, style change, edit, domain style, or
unsupported. Caption and question requests stop after Vision Understanding. The other
three continue through prompt engineering, generation and, when enabled, critique. The
ablation sets `use_critique=False`, which skips critique and therefore all revisions.

## Generation

Style change runs Stable Diffusion 1.5 image-to-image with the adapter disabled. Domain
style runs the same pipeline with the Part 2 Rank 32 LoRA enabled. Edits run
instruct-pix2pix. Each generation records model, adapter, prompt, seed, steps and the
safety result. The first pass uses seed 266 and each revision takes the next seed.

## The two-revision cap

The orchestrator enforces the cap through `state.can_revise`. The critic reports its real
verdict even when no revisions remain. Given a usable instruction the orchestrator may
generate twice more, so three generations at most. If the last verdict is `revise` the
system keeps it and says why it stopped. It also stops, without claiming acceptance, when
the critic says `revise` but gives no usable fix.

The 41-request run predates this. In that version hitting the cap could rewrite the final
verdict as `accept`, which is why its critic agreement needs a caveat. Do not relabel
those results using the current behaviour.

## Safety and image instructions

The Planner blocks requests it recognises as sexual, graphically violent, or a deceptive
edit of a real person, before any model loads. The diffusion backends require a safety
checker and a flagged generation is refused. With critique enabled the vision model also
judges the finished image. These are useful boundaries, not a guarantee.

Text found in an input image is transcribed into `state.vision.text_in_image` and never
joined to the generation prompt. That covers instructions carried by the image. It does
not cover instructions typed into the request itself, which only the Planner screens. See
`docs/SAFETY_ANALYSIS.md` for the recorded results, including the one case that failed its
rubric.

## Trace and testing

Every finished request writes `build/traces/<request_id>.json`: status, timings, each
agent's summary and detail, model settings and the critique history. `PART3_BUILD`
redirects new output. The Gradio app reads the same fields from the shared state.

The CPU tests use a stub backend, so they prove the orchestration behaves and say nothing
about image quality. The recorded run and the demo traces are the evidence for that.
