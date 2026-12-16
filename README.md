# Team Puffi: ARC White-Box Estimation Challenge 2026

Code and write-ups for Team Puffi's three prizes in the
[ARC White-Box Estimation Challenge 2026](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026), see [here](https://www.aicrowd.com/challenges/arc-white-box-estimation-challenge-2026/winners).

The task: given the weights of a random ReLU network, estimate each neuron's mean activation over Gaussian inputs,
more accurately than sampling at the same compute.

$$
h^{(0)} = x \sim \mathcal{N}(0, I_n), \qquad h^{(\ell)} = \mathrm{ReLU}\big(W^{(\ell)} h^{(\ell-1)}\big), \qquad \ell = 1, \dots, L
$$

$$
\text{estimate} \quad \mu^{(\ell)}_i = \mathbb{E}_x\big[h^{(\ell)}_i\big] \quad \text{for every neuron } i = 1, \dots, n \text{ and every layer } \ell
$$

Here $n$ is the width and $L$ the depth: $n = 256$, $L = 32$ in Phase 1 and $n = 1024$, $L = 16$ in Phase 2. The weights
$W^{(1)}, \dots, W^{(L)}$ are given and fixed; the expectation is over the input $x$ only. The score is the mean squared
error of the final-layer estimate, multiplied by a factor that grows with the compute used.

| folder | prize | submission |
|---|---|---|
| [`winner_phase1/`](winner_phase1/) | Phase 1, first place | #327950 |
| [`algorithmic_prize_phase1/`](algorithmic_prize_phase1/) | Phase 1, Algorithmic Contribution Prize | #327725 |
| [`algorithmic_prize_phase2/`](algorithmic_prize_phase2/) | Phase 2, Algorithmic Contribution Prize | #337631 |

Each folder holds the write-up (PDF), the exact code of the submission as uploaded, and a short `README.md`.

Team: Cipo and lawrence_dam (Phase 1), joined by andrew_epstein (Phase 2).
GitHub: [Saladino93](https://github.com/Saladino93), [Eppie](https://github.com/Eppie), [lhd23](https://github.com/lhd23).

## License

Code: MIT, see [`LICENSE`](LICENSE). Write-ups: copyright of their authors.
