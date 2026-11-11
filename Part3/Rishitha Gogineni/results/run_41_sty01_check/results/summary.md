# Run summary

Measured, not judged. Verdicts come from the two rating sheets.

- cases run: 2 (2 scenario runs, 0 red-team)
- crashed: 0
- refused: 0
- unreadable image: 0
- needed clarification: 0

## Ablation

- with critique: 278.1 s over 1 runs
- without critique: 12.3 s over 1 runs
- time saved without the critic: 96 per cent

P4 predicted roughly half, and is falsified below about 40 per cent.

## Revisions

- cases that revised at least once: 1
  - sty01: 2 revision(s), verdicts ['revise', 'revise', 'accept']

P1 predicted sty01 would use both revisions and still not accept.

## Style measurements

| case | mode | image-image | prompt in | prompt out | delta | numeric conditions |
|---|---|---|---|---|---|---|
| sty01 | with_critique | 0.80713 | 0.32275 | 0.35767 | 0.03492 | met |
| sty01 | without_critique | 0.66162 | 0.31616 | 0.31299 | -0.00317 | not met |

Conditions: image-image at or above 0.8, prompt delta at or above 0.01. Meeting them is necessary, not sufficient: the rubric also asks a person to look at the image.
