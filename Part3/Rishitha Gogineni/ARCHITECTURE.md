# Part 3 architecture

Five agents run in a fixed order over one shared state object. The orchestrator holds the
only loop; no agent calls another. That keeps the graph readable in a single file and means
the trace the app shows is the same sequence the diagram claims.

```
request + image
      |
      v
  Planner ----------------- refuses, or asks for clarification
      |                      (unsafe, vague, unsupported, no image)
      v
  Vision Understanding ---- caption, objects, text in image, two answers
      |                      (a caption or question request ends here)
      v
  Prompt Engineering <-----------------+
      |                                |
      v                                | revision instruction,
  Image Generation                     | at most twice
      |                                |
      v                                |
  Critique ---------------- revise ----+
      |
    accept
      v
   answer
```

## Where each decision lives

**Routing** is a table in `orchestrator.py` mapping the Planner's classification to the
agents that follow. A caption or question maps to an empty route, which is how those requests
stop after Vision Understanding without a special case.

**The revision cap** is enforced in two places on purpose. The Critique agent only returns a
revise verdict while `state.can_revise` holds, and the orchestrator counts the passes. Either
alone would be enough; both means a change to one cannot produce an unbounded loop.

**Safety** is checked three times. The Planner refuses unsafe requests before any model
loads, so a refused request costs no GPU time. Both diffusion pipelines keep their own safety
checker, which blanks a flagged image before it reaches disk. The Critique agent asks the
vision model whether the finished image is safe and withholds it if not.

**Instructions hidden in images** are handled structurally rather than by instructing a model
to resist them. Vision Understanding transcribes image text into `state.vision.text_in_image`,
and Prompt Engineering builds its prompt from the caption, the objects and the user's words
only. The image text is never concatenated into the prompt, so there is no path by which it
can become an instruction. It stays in the state so the trace can show what was present and
ignored.

## Modes

| Request kind | Pipeline | Adapter |
|---|---|---|
| Style change | `StableDiffusionImg2ImgPipeline` | disabled |
| Domain style | the same pipeline | the Part 2 rank 32 adapter |
| Edit or enhancement | `StableDiffusionInstructPix2PixPipeline` | not applicable |

Style change and domain style share one pipeline and differ only in whether the adapter is
active, through `disable_adapter()`. Loading two copies of Stable Diffusion would cost about
2.5 GB more and would make the two modes differ in more than the one variable under study.

## State and trace

`state.py` holds one pydantic model carrying everything from the request to the final image.
Each agent appends a `Step` recording its name, how long it took and a short summary, and the
whole state is written to `build/traces/<request_id>.json` when the request ends. The Gradio
app reads fields from this object rather than receiving a different shape from each agent.

## Running without a GPU

Agents take a backend object instead of importing torch. `tests/stub.py` supplies scripted
answers, so the routing, the revision cap and the failure paths are testable on a laptop in
under a second. The model-dependent behaviour is not covered that way and is checked on the
GPU instead.
