# Part 2: Pokémon LoRA, Dhruv Patel

Independent implementation: SD1.5 baseline versus UNet LoRA ranks4/16, both1500updates, effective batch4, learning rate0.0001, seed266. Frozen749/84 split over833 images; related dHash groups kept together. No teammate source adopted.

## Files
- src/part2: training, data split finalization and evaluation code.
- data: exact frozen train/test manifests and20 evaluation prompts.
- configs: equal-budget settings and fixed inference settings.
- notebooks: setup, training/evaluation sources and executed copies.

Execution was on Colab A10040GB. Persistent artifacts: MyDrive/DATA266_Lab2/Part2/Dhruv Patel/pokemon. Source images, training cache, adapters, checkpoints, logs,120generated images and measured results are there. Base weights are reconstructable from the pinned Hub revision; no credentials are stored in this repository.

The notebooks call the matching checksummed source snapshots on Drive, not the Mac filesystem. To run source directly on a prepared Colab runtime, use python src/part2/train.py and python src/part2/evaluate.py with their documented mode arguments. P2_ROOT overrides the persistent experiment root. The data finalization script records the exact initial split protocol and should not be rerun to change an already frozen test set.

Measured results: base KID0.06483,CLIP33.2198,LPIPS0.84118; rank4 KID0.04255,CLIP31.9753,LPIPS0.79244; rank16 KID0.03808,CLIP32.2778,LPIPS0.77283. Read executed notebook outputs for provenance and definitions. KID uses only20in-domain generations per model and is noisy. CLIP is100*max(0,cosine). One rank4 image was filtered and retained as black, not regenerated. Training-loop times488.25s/510.10s include checkpoints but exclude cache/model loading. Actual16GBGPU execution is not yet verified; the A100 trainer imposed a15GiBallocator cap.

Dataset: reach-vb/pokemon-blip-captions,revision3790f29981f74ca26bf11662048342e19c5b615e; card declares CC-BY-NC-SA-4.0. Underlying Pokémon character rights remain, noncommercial research only. SD1.5 base revision451f4fe16113bff5a5d2269ed5ad43b0592e9a14 uses CreativeML OpenRAIL-M. This note does not establish legal clearance for unrestricted distribution.

Pending: actual3rater blinded25pair human evaluation, final model review, HF publication after approval, report integration and16GBvalidation. No fabricated human ratings. No HF or GitHub upload has occurred.
