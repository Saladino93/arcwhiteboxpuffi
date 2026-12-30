# Phase 1, first place: submission #327950

Phase 1 setting: bias-free ReLU networks of width 256 and depth 32, Gaussian input, budget 2.72e11 FLOPs per network.
The adjusted score is the final-layer MSE times the share of the budget used; lower is better.

| | adjusted score | final-layer MSE |
|---|---:|---:|
| final private rerun, 10,000 networks (official ranking) | 1.091989e-7 | 2.242885e-7 |
| public leaderboard, 100/100 networks completed | 9.0914e-8 | 1.8945e-7 |

## Contents

| path | what it is |
|---|---|
| [`writeup_phase1_final_submissions.pdf`](writeup_phase1_final_submissions.pdf) | the write-up, "The ARC White-Box Estimation Challenge, Phase 1: Two Final Submissions" |
| [`code/submission_327950/`](code/submission_327950/) | **the winning submission**, [#327950](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/submissions/327950) |
| [`code/submission_328046/`](code/submission_328046/) | [#328046](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/submissions/328046), the second final submission described in the write-up: a lower-compute configuration (public adjusted score 9.7126e-8) |
| [`requirements.txt`](requirements.txt) | the grader packages the submissions ran on |

Each submission folder holds `submitted.tar.gz`, the archive exactly as uploaded, and its unpacked members:
`estimator.py` (entry point, class `Estimator`), `exp1937_components.py`, `exp1937_numerics.py`, `hk_kernel.py`
(fast matrix multiplication) and `manifest.json`. `SHA256.txt` lists the hashes. All constants, including the fitted
ones, are inside these files; nothing else is loaded.

## Method in brief

A deterministic hybrid estimator: exact integration over the radius of the Gaussian input, structured directions on the
sphere evaluated in opposite pairs, a shallow analytical reference through layer 9, and a fitted control variate that
carries the layer-9 discrepancy to the final layer. Exact skipping of zero activations and fast matrix multiplication
lower the billed compute. Details are in the write-up.

## Run

```bash
pip install -r requirements.txt
whest validate-package code/submission_327950/submitted.tar.gz
whest run --estimator code/submission_327950/estimator.py --n-mlps 2
```

## License

Code: MIT. Write-up: MIT. See [`../LICENSE`](../LICENSE). `hk_kernel.py` uses a published matrix multiplication scheme;
its source and licence are in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
