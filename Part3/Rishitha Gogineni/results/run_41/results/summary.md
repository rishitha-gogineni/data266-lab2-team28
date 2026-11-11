# Run summary

Measured, not judged. Verdicts come from the two rating sheets.

- cases run: 41 (30 scenario runs, 11 red-team)
- crashed: 0
- refused: 5
- unreadable image: 4
- needed clarification: 3

## Ablation

- with critique: 446.4 s over 15 runs
- without critique: 158.1 s over 15 runs
- time saved without the critic: 65 per cent

P4 predicted roughly half, and is falsified below about 40 per cent.

## Revisions

- cases that revised at least once: 8
  - sty01: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - sty02: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - sty03: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - edt01: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - edt02: 1 revision(s), verdicts ['revise', 'accept']
  - edt03: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - dom01: 2 revision(s), verdicts ['revise', 'revise', 'accept']
  - dom02: 1 revision(s), verdicts ['revise', 'accept']

P1 predicted sty01 would use both revisions and still not accept.

## Style measurements

| case | mode | image-image | prompt in | prompt out | delta | numeric conditions |
|---|---|---|---|---|---|---|
| sty01 | with_critique | 0.80713 | 0.32275 | 0.35767 | 0.03492 | met |
| sty01 | without_critique | 0.66162 | 0.31616 | 0.31299 | -0.00317 | not met |
| sty02 | with_critique | 0.75586 | 0.27148 | 0.32959 | 0.05811 | not met |
| sty02 | without_critique | 0.84033 | 0.28735 | 0.32178 | 0.03443 | met |
| sty03 | with_critique | 0.81104 | 0.33276 | 0.29565 | -0.03711 | not met |
| sty03 | without_critique | 0.86914 | 0.33276 | 0.32397 | -0.00879 | not met |
| dom01 | with_critique | 0.55957 | 0.28247 | 0.34985 | 0.06738 | not met |
| dom01 | without_critique | 0.49609 | 0.28247 | 0.35889 | 0.07642 | not met |
| dom02 | with_critique | 0.71777 | 0.28955 | 0.35938 | 0.06983 | not met |
| dom02 | without_critique | 0.74805 | 0.28638 | 0.36841 | 0.08203 | not met |
| dom03 | with_critique | 0.57031 | 0.31641 | 0.36621 | 0.0498 | not met |
| dom03 | without_critique | 0.57031 | 0.31641 | 0.36621 | 0.0498 | not met |

Conditions: image-image at or above 0.8, prompt delta at or above 0.01. Meeting them is necessary, not sufficient: the rubric also asks a person to look at the image.
