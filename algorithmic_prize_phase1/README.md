# Phase 1, Algorithmic Contribution Prize: submission #327725

**Separate-Universe Response Closure for Deep ReLU Networks.**

Phase 1 setting: bias-free ReLU networks of width 256 and depth 32, Gaussian input, budget 2.72e11 FLOPs per network.

| public leaderboard, 100/100 networks completed | |
|---|---:|
| adjusted score | 1.6533e-6 |
| final-layer MSE | 2.6597e-6 |
| share of the FLOP budget used | 62.2 % |

## Contents

| path | what it is |
|---|---|
| [`writeup_separate_universe_response_closure.pdf`](writeup_separate_universe_response_closure.pdf) | the write-up |
| [`code/submission_327725/`](code/submission_327725/) | the submission, [#327725](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/submissions/327725) |
| [`requirements.txt`](requirements.txt) | the grader packages the submission ran on |

The submission folder holds `submitted.tar.gz`, the archive exactly as uploaded, and its unpacked members:
`estimator.py` (the whole estimator in one file, class `Estimator`) and `manifest.json`. `SHA256.txt` lists the hashes.
The fitted coupling constants are inside `estimator.py`; nothing else is loaded.

## Method in brief

The estimator propagates no sampled inputs. Like ARC's K = 3 cumulant propagation, it carries a mean, a covariance and
a structured third cumulant through the layers. It adds a new closure for the fourth cumulant: the fourth cumulant is
regenerated from at most four covariance-response modes with a small fitted coupling matrix. The idea comes from the
separate-universe picture and super-sample covariance in cosmology, where a background mode modulates the covariance.
On a matched panel of 30 networks it lowers the final-layer MSE by 77 % against factorized K = 3 and by 48 % against
factorized K = 4. It remains less accurate than the sampling references at layer 32, as the write-up states.

## Run

```bash
pip install -r requirements.txt
whest validate-package code/submission_327725/submitted.tar.gz
whest run --estimator code/submission_327725/estimator.py --n-mlps 2
```

## Credits

- **Cumulant propagation.** The method extends ARC's K = 3 cumulant propagation (Wu et al. 2026, cited in the
  write-up). ARC's code is at
  [alignment-research-center/mlp_cumulant_propagation](https://github.com/alignment-research-center/mlp_cumulant_propagation)
  (MIT, Copyright (c) 2026 Alignment Research Center).
- **Fast matrix multiplication.** `estimator.py` uses Strassen's algorithm (1969) in Winograd's variant, written out
  directly. It uses no coefficient table from another source.
- **Separate-universe picture.** The closure idea comes from the separate-universe approach and super-sample covariance
  in cosmology; the write-up gives the references.

The licence texts and the full references are in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## License

Code: MIT. Write-up: MIT. See [`../LICENSE`](../LICENSE).
