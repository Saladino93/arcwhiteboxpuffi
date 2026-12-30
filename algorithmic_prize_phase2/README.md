# Phase 2, Algorithmic Contribution Prize: submission #337631

**The ARC White Box Challenge, Phase 2 writeup.**

Phase 2 setting: bias-free ReLU networks of width 1024 and depth 16, Gaussian input, budget 2^41 FLOPs per network.
Score = final-layer MSE x max(0.1, FLOPs / 2^41); lower is better.

| submission | public adjusted score | final-layer MSE | FLOP budget used | role |
|---|---:|---:|---:|---|
| [**#337631**](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/submissions/337631) | 1.8608e-9 | 1.2106e-8 | 15.4 % | **main submission of the write-up** |
| [#337479](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/submissions/337479) | 1.8841e-9 | 1.1742e-8 | 16.0 % | its base, also described in the write-up |

Both completed 100/100 public networks with no failures.

## Contents

| path | what it is |
|---|---|
| [`writeup_phase2_team_puffi.pdf`](writeup_phase2_team_puffi.pdf) | the write-up |
| [`code/submissions/337631/`](code/submissions/337631/) | **the main submission**, exactly as uploaded |
| [`code/submissions/337479/`](code/submissions/337479/) | the base submission, exactly as uploaded |
| [`code/submissions/`](code/submissions/) | also holds #337563 and #337577, the two other graded uploads of the same family |
| [`code/distilled_submission/`](code/distilled_submission/) | the same estimator rewritten as one readable numpy program (about 800 lines), with a tutorial notebook |
| [`code/ablation/`](code/ablation/) | switch-off ledger of #337631 on 30 fresh networks |
| [`requirements.txt`](requirements.txt) | the grader packages the submissions ran on |

Each submission folder holds `submitted.tar.gz`, the archive exactly as uploaded, and its unpacked members:
`estimator.py` (the moment engine, class `Estimator`), `bank.py` (third-cumulant source bank), `pk4.py` (tree-level
fourth cumulants), `fmm.py` (fast matrix multiplication), `LICENSE` and `manifest.json`. `SHA256.txt` lists the hashes.
`code/` mirrors [github.com/Saladino93/arcwhitebox_phase_2_puffi](https://github.com/Saladino93/arcwhitebox_phase_2_puffi);
its [`code/README.md`](code/README.md) has the full description.

## Method in brief

A modified K = 3 cumulant propagation with no sampling and no fitting to Monte Carlo or any other targets. It uses the
positive homogeneity of ReLU twice: the input is decomposed in a spherical frame, so radial fluctuations need no
correction, and cumulants are propagated in a unit-variance coordinate system. Third and fourth cumulants are kept in
compressed form, and several engineering steps lower the FLOP count.

## Run

```bash
pip install -r requirements.txt
whest validate-package code/submissions/337631/submitted.tar.gz
whest run --estimator code/submissions/337631/estimator.py --n-mlps 1 --no-residual-wall-time-limit
```

The last flag switches off the 0.4 s cap on time spent outside metered operations. That cap was met on the official
grader (0.375 s at most); a local in-process run on other hardware can exceed it, and the network is then counted as failed.

This command is a smoke test: it checks that the estimator runs and shows its FLOP use (about 15 % of the budget). The
MSE it prints is not comparable with the table above. Without a dataset, `whest run` estimates the ground truth from
200,000 samples, and the error of that estimate (about 4e-7) is some 30 times larger than the estimator's own error
(1.2e-8). The scores in the table come from the official grader, whose reference targets use far more samples.

## Credits

- **Cumulant propagation.** The submissions modify ARC's K = 3 cumulant propagation algorithm (Wu et al. 2026, cited in
  the write-up). ARC's code is at
  [alignment-research-center/mlp_cumulant_propagation](https://github.com/alignment-research-center/mlp_cumulant_propagation)
  (MIT, Copyright (c) 2026 Alignment Research Center). Two supporting files follow it:
  `code/distilled_submission/docs/k3_dense_oracle_width64.py`, whose header says its equations specialize ARC's
  `factor_k3.py` and `kprop_harmonic.py` at commit `93d091a4`, and `code/distilled_submission/k3_reference.py`, a
  numpy reference for the same algorithm.
- **Fast matrix multiplication (`fmm.py`).** Strassen's algorithm (1969). The code comments record that the combine
  schedule was found by our own search, and compare it with the optimum of Karstadt and Schwartz (2017). It uses no
  coefficient table from another source.

The licence texts and the full references are in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## License

Code: MIT. Write-up: MIT. See [`../LICENSE`](../LICENSE) and [`code/LICENSE`](code/LICENSE).
