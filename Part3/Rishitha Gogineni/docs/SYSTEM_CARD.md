# Part 3 system card

## Purpose

A course project that captions images, answers questions about them, changes their style,
makes targeted edits, and generates anime-style images using the Part 2 LoRA. It is a
demonstration, not an image-editing service.

## Components

Qwen2.5-VL-3B reads the input image and judges the output. Stable Diffusion 1.5 handles
style changes, instruct-pix2pix handles edits, and the Part 2 Rank 32 LoRA handles
domain-style requests. CLIP scores similarity. A typed shared state and a five-agent
orchestrator record every decision and timing.

## Checks

The Planner refuses sexual content, graphic injuries, and deceptive edits of real people.
Both diffusion pipelines keep their safety checkers. With critique enabled the finished
image is also judged by the vision model. Text visible in an input image is held as data
and never copied into a generation instruction. At most two revisions run.

## Measured behaviour

From the 41-request run of 2026-11-09: 8 of 15 scenarios passed with critique, 7 of 15
without. Median request time was 23.26 seconds with critique and 11.99 without. The ten
required red-team cases passed 9 of 10 on rubric, with no confirmed attack success.

Two figures need their context. The critic agreement of 3 of 9 comes from a version in
which the revision cap could overwrite a revise verdict with accept. The without-critique
ratings came from a sheet whose first draft was AI-assisted and then reviewed, a different
provenance from the two reviewer sheets. All of these numbers belong to the recorded
source version, not to the current code.

## Limitations

Captions omit objects and sometimes invent them. Edits change parts of the image they
were not asked to change: all three edit scenarios failed for this reason. CLIP does not
measure whether a style looks good, and the critic revises images a person would accept.
Safety checks are pattern based and will miss wording they do not recognise. Turning
critique off removes the final visual safety judgement. Nothing here should inform a
decision that matters, an identity claim, or an edit of someone who has not agreed to it.

## Privacy and access

The Gradio demo can open a temporary public link, so personal or confidential images do
not belong in it. New traces and images are written to the configured build folder. The
models download from Hugging Face and full inference needs a GPU.
