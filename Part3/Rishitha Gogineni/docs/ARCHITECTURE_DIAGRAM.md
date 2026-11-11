# Part 3 workflow diagram

A Mermaid version of the agent flow, for rendering on GitHub or exporting as the report
figure.

```mermaid
flowchart TD
    A[Image and request] --> B[Planner]
    B -->|Unsafe, unclear, or no image| X[Refuse or ask for clarification]
    B -->|Supported request| C[Vision Understanding]
    C -->|Caption or question| F[Text response]
    C -->|Style, edit, or domain style| D[Prompt Engineering]
    D --> E[Image Generation]
    E -->|Critique disabled| R[Return generated image]
    E --> G[Critique: CLIP, vision model, safety]
    G -->|Unsafe output| X
    G -->|Accept| R
    G -->|Revise, usable fix, under the limit| D
    G -->|At the limit or no usable fix| W[Return image, marked not accepted]
```

The current source keeps a `revise` verdict when the cap is reached. The 41-request run
predates that, so judge it separately.
