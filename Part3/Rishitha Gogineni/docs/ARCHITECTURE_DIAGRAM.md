# Part 3 workflow diagram

This is a Mermaid version of the agent flow. It can be rendered in GitHub Markdown or exported as a figure for the final report.

```mermaid
flowchart TD
    A[Image and request] --> B[Planner]
    B -->|Unsafe, unclear, or no image| X[Refuse or ask for clarification]
    B -->|Supported request| C[Vision Understanding]
    C -->|Caption or question| F[Text response]
    C -->|Style, edit, or domain style| D[Prompt Engineering]
    D --> E[Image Generation]
    E -->|Critique disabled| R[Return generated image]
    E --> G[Critique: CLIP, VLM, safety]
    G -->|Unsafe output| X
    G -->|Accept| R
    G -->|Revise; actionable fix; under limit| D
    G -->|At two-revision limit or no usable fix| W[Return image with warning: not accepted]
```

The current source keeps `revise` when the revision cap is reached. The original 41-case experiment was recorded before that correction and should be evaluated separately.
