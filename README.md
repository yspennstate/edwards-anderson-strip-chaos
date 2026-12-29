# Weak Domain Walls, Disorder Chaos, and Spin-Glass Susceptibility in Gaussian Edwards–Anderson Strips

**Preprint DOI:** [10.5281/zenodo.25649493](https://doi.org/10.5281/zenodo.25649493)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; work done while in research partnership with Axia, BRAG Research Partnership)

## Overview

This repository contains the LaTeX source, compiled PDF, six publication-grade vector figures, live-verified bibliography metadata, and self-contained verification script for *Weak Domain Walls, Disorder Chaos, and Spin-Glass Susceptibility in Gaussian Edwards–Anderson Strips*.

The manuscript establishes **10 Theorems, 3 Corollaries, and 2 Propositions** for Gaussian and general atomless Edwards–Anderson spin glasses on strips and cylinders:

1. **Unified Zero-Gap Wall Measure & Crossover Laws (Theorem 1, Corollary 1):** Under fixed width $w \ge 1$ or diverging width $w\log(w+1) \le 10^{-3}\log n$, a single finite positive measure $\nu_w$ on wall sizes $m \ge w$ governs the clamped end-twist $n r_w D \Rightarrow \mathrm{Exp}(1)$ in law and all positive moments, Ornstein–Uhlenbeck bond-rotation site-overlap chaos if and only if $n b_w\sqrt{p} \to \infty$ (with $R_a \Rightarrow I_h$ and $\mathbb{E}[R_a^2] \to F(2h)$), the joint low-temperature susceptibility limit $(n r_w D, X_n(T)) \Rightarrow (\min y, \mathcal{X}_t)$ with mean $F(t)$ and strictly positive disorder variance, and a $1/2$-stable Hermite spectral degree law $K/(n b_w)^2 \Rightarrow Y_d$ with Laplace transform $e^{-2d\sqrt{2s}}$.
2. **Transverse Sensitivity, Atomless Uniqueness, and Resampling Chaos (Theorems 2–4):** On any fixed finite connected cross-section $\Lambda$, we establish exact bulk transverse bond sensitivity $n\,\mathbb{P}(\sigma_e^{++}\neq\sigma_e^{+-}) \to c_\tau$ (showing one aligned end reversal witnesses asymptotically all bulk sensitivity), almost-sure ground-state pair uniqueness with exponentially decaying local-determination radius for all iid real atomless bond laws including purely antiferromagnetic couplings on odd cylinders, and the exact fixed-end resampling site-chaos threshold $np \to \infty$.
3. **Finite-Twist Survival, Short-Wall Exclusion, and Initial Susceptibility Slope (Theorems 5–7, Proposition 1, Corollary 2):** At arbitrary aspect ratio ($n \ge 2, w \ge 1$), Gaussian cone log-concavity yields $\mathbb{P}(D > u) \le e^{-d_{n,w}u}$ and an explicit exponential rate floor $A_w$; for all $n \ge 3$ and $0 < u \le \infty$, short walls obey $\mathbb{P}(M_D \le (1+\delta)w \mid D \le u) \le C e^{-cw}$; a forcing-free seam-flip bound gives $\sum_m m\nu_w(m) \ge \sqrt{2/\pi} \ge r_w$; and the zero-temperature susceptibility slope satisfies $s_{n,w}/(n r_w) \to 1/3$ alongside terminal clamped response $\mathbb{E}[Y(T)] \to e^{-t}$.
4. **Finite-Block Coalescence, Simultaneous Thermal–Bond Covariance, and Exact One-Step Laws (Theorems 8–10, Corollary 3, Proposition 2):** We establish the exact top-slice zero-gap sampling identity, exponential span tail and unbiased local rate estimator $\hat{\lambda}$, exact random-window zero-gap sampling, simultaneous thermal–bond cross-replica response $\mathbb{E}[X_n^\times(T,a)] \to F(K_w(\tau,c))$ and disorder covariance $C(t,\kappa)$ (with asymptotic independence as $na \to \infty$), one-face perimeter single-change rigidity and exponential coalescence radius $k \le e^{18w}$, exact radius-one costs $\log p_1(w) = -2w\log w + O(w)$ and $1-\rho_1 = \mathbb{E}\prod_{i=1}^{w-1} 2\Phi(-c_i)$, and the exact one-step single-product law $S_j$.
5. **Numerical Checks & Software Backward-Sampler Protocol:** `code/verify_and_plot.py` evaluates analytical constants, tails, and the unique variance-maximum derivative bracket ($t_* \approx 1.2516$) in 55-digit ball arithmetic (`python-flint`), checks batch-vectorized bitwise dynamic programming and exact finite-temperature transfer matrices against brute-force $2^{nw}$ enumeration (`6.66e-16`), checks perimeter rigidity across 7,240 pin pairs with zero violations, runs tilted and ordered-list importance samplers through $w=256$, and validates in software a `uint32` threshold-table backward sampler with 31-bit uniform words (`57,344 B` block memory at $w=3, n=256$, exact-CDF rounding TV bound $< 2\times 10^{-6}$).

## Repository Contents

- `tex/main.tex` — Complete self-contained LaTeX manuscript (including full linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/` — Six vector PDF figures generated directly by `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — 55-digit ARB, bitwise DP, exact transfer-matrix, importance-sampling, and software backward-sampler verification script.
- `data/verification_summary.json` — Machine-readable summary of all numerical outputs and runtime environment.
- `data/verified_refs.json` — Live-verified bibliographic metadata (arXiv, Zenodo, Crossref/OpenAlex).

## Reproduction

```bash
pip install numpy scipy matplotlib python-flint
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## License

This work is released under the Creative Commons Attribution 4.0 International License (CC BY 4.0).
