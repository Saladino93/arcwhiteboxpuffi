# Third-party material and credits

Team Puffi's own code and write-ups in this repository are released under the MIT License, see [`LICENSE`](LICENSE).
This file lists material that comes from other authors, with its licence, and the published algorithms the code uses.
The submitted files themselves are kept byte-identical to the uploads, so the credits are given here and not inside them.

## 1. ARC cumulant propagation code (MIT)

Source: [alignment-research-center/mlp_cumulant_propagation](https://github.com/alignment-research-center/mlp_cumulant_propagation),
commit `93d091a4c26c042bfffa28f2e76a81bc0aba94bb`, files `src/mlp_kprop/factor_k3.py` and `src/mlp_kprop/kprop_harmonic.py`.

Where it is used here:

- [`algorithmic_prize_phase2/code/distilled_submission/docs/k3_dense_oracle_width64.py`](algorithmic_prize_phase2/code/distilled_submission/docs/k3_dense_oracle_width64.py).
  Its header states that its equations specialize the two files above.
- [`algorithmic_prize_phase2/code/distilled_submission/k3_reference.py`](algorithmic_prize_phase2/code/distilled_submission/k3_reference.py)
  is a numpy reference for the same K = 3 algorithm.

More broadly, the Phase 2 submissions modify ARC's K = 3 cumulant propagation algorithm, and the Phase 1 Algorithmic
Contribution submission (#327725) carries the same kind of state (mean, covariance, structured third cumulant). Both
write-ups say so and cite ARC's work.

```text
MIT License

Copyright (c) 2026 Alignment Research Center

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Fast matrix multiplication scheme from `fast-matmul` (BSD-2-Clause)

Source: [arbenson/fast-matmul](https://github.com/arbenson/fast-matmul) by Austin R. Benson and Grey Ballard.

Where it is used here: `hk_kernel.py` in the two Phase 1 submissions,
[`winner_phase1/code/submission_327950/`](winner_phase1/code/submission_327950/) and
[`winner_phase1/code/submission_328046/`](winner_phase1/code/submission_328046/). The kernel multiplies 3 x 2 by 2 x 3
blocks with 15 products. The code comments label the scheme `hk323-15-94`, which is the file
`codegen/algorithms/hk323-15-94` of that repository, and our Phase 1 experiment records list it with that source. The
scheme itself is due to Hopcroft and Kerr (reference below).

```text
Copyright (c) 2014, Sandia Corporation.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 3. Published algorithms the code implements

No code was copied for these; they are credited as the source of the ideas.

- V. Strassen, "Gaussian elimination is not optimal", Numerische Mathematik 13 (1969). Used in the variant due to
  S. Winograd in `hk_kernel.py` (Phase 1, #327950 and #328046) and in the `estimator.py` of #327725, and in `fmm.py`
  (Phase 2).
- J. E. Hopcroft and L. R. Kerr, "On minimizing the number of multiplications necessary for matrix multiplication",
  SIAM Journal on Applied Mathematics 20 (1971). The rectangular scheme of section 2.
- E. Karstadt and O. Schwartz, "Matrix multiplication, a little faster", SPAA 2017. A comment in `fmm.py` (Phase 2)
  compares the combine schedule found by our own search with the optimum of this paper.
- A. R. Benson and G. Ballard, "A framework for practical parallel fast matrix multiplication", PPoPP 2015. The paper
  behind the repository of section 2.
- A. M. Kerdock, "A class of low-rate nonlinear binary codes", Information and Control 20 (1972), and A. R. Calderbank,
  P. J. Cameron, W. M. Kantor and J. J. Seidel, "Z4-Kerdock codes, orthogonal spreads, and extremal Euclidean
  line-sets", Proceedings of the London Mathematical Society 75 (1997). The Kerdock frames of `exp1937_components.py`
  (Phase 1) are generated in code from this construction.
- R. Gold, "Maximal recursive sequences with 3-valued recursive cross-correlation functions", IEEE Transactions on
  Information Theory 14 (1968). The power function of one further frame in `exp1937_components.py`.
- P. J. Acklam's rational approximation of the inverse normal cumulative distribution function, and the constants of
  C. Wellons's `lowbias32` integer hash. Both are used as short numerical routines in `exp1937_components.py`.
