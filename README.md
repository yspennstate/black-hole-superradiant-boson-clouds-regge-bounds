# Exact Spectral Bounds for Black-Hole Superradiant Boson Clouds, Gravitational-Wave Saturation, Bosenova Thresholds, and Regge-Plane Exclusion

**Zenodo Preprint:** DOI [10.5281/zenodo.25725825](https://doi.org/10.5281/zenodo.25725825) — [Zenodo Record 25725825](https://zenodo.org/record/25725825)

**Author:** Yitzchak Shmalo
**Affiliations:** Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; Axia (BRAG Research Partnership).

## Overview

This repository contains the LaTeX source, compiled PDF, $75$-digit `python-flint` ARB interval-arithmetic, Leaver continued-fraction, direct 2D quadrature, and DOP853 ODE verification script, machine-readable numerical outputs, and all $12$ vector PDF figures for *Exact Spectral Bounds for Black-Hole Superradiant Boson Clouds, Gravitational-Wave Saturation, Bosenova Thresholds, and Regge-Plane Exclusion*.

### Main Results (5 Theorems)

- **Theorem 2.1:** Exact matched-asymptotic Detweiler growth rate ($C_{0,1}=1/48$ for mode amplitude $\omega_I$, $1/24$ for energy growth $\Gamma_{\mathrm{SR}}=2\omega_I$), exact $2p$ polynomial envelope $Q_\chi(x)=x^9(\chi-x)(1-2\chi x+x^2)$ with proved strict unimodality on $(\frac{3}{4}\chi,\frac{9}{10}\chi)$, exact extremal peak $3^8/2^{37}$ at $\alpha=3/8$, and direct benchmark against exact Kerr Leaver continued-fraction eigenvalues ($M\omega_I = 1.504\times 10^{-7}$ at $\alpha=0.42,\ \chi=0.99$).
- **Theorem 3.1:** Exact closed-form single-mode Kerr spin-down trajectory $x = M_f/M_i = 2q/(1+\sqrt{1-4p^2q^2})$, exact irreducible-mass identity $M_{\mathrm{irr},f}^2/M_i^2 = q x > (1+\sqrt{1-\chi_i^2})/2$ (strict Hawking area growth), and exact Cardano global maximum cloud mass fraction $f_c^{\max} = (s-1)(2-s)/(3s-2) \approx 9.7320\%$ ($s^3 - s - 2 = 0$).
- **Theorem 4.1:** Exact cancellation $I_0(s_k) + 2 I_1'(s_k) \equiv 0$ for the gauge-dependent flat-space TT projection of the spatial scalar-gradient stress alone (leaving $\frac{9\pi^2}{655360}(M_c/M)^2\alpha^{16}$, distinct from the physical $O(\alpha^{14})$ flat-Teukolsky and Brito--Cardoso--Pani Schwarzschild RWZ emission), exact Bernoulli growth-emission saturation ODE, hyperbolic post-saturation decay $y(t)=y_{\max}/(1+\Delta t/\tau_{\mathrm{GW}})$, and positive self-gravity frequency drift $\dot{f}_{\mathrm{GW}} = +\frac{237}{1280\pi}\alpha^2\mu\gamma_{\mathrm{GW}} y^2 > 0$.
- **Theorem 5.1:** Exact rational $2p$ Coulomb self-gravity integral $I_{\mathrm{sg}} = \frac{237}{1280} = 0.18515625$, quartic overlap $I_4 = \frac{3}{1024\pi}$, and exact radial variational saddle-node Bosenova collapse threshold $M_c^{\mathrm{BN}}/M = 2K_{\mathrm{BN}}/(1+\sqrt{1+\frac{237}{160}K_{\mathrm{BN}}})$ with $K_{\mathrm{BN}} = \frac{1024\pi}{9}f_a^2/(M_{\mathrm{Pl}}^2\alpha^2)$.
- **Theorem 6.1:** Exact Regge-plane spin-exclusion boundary $\chi_{\mathrm{crit}}(M;\mu,\tau_{\mathrm{BH}})$, continuous-GW strain law $h_0 = \frac{c}{\pi f_{\mathrm{GW}} d_L}\sqrt{\frac{5}{2} P_{\mathrm{GW}}^{\mathrm{geom}}}$, and confrontation with published stellar and supermassive black-hole spin observations (Cygnus X-1, GRS 1915+105, NGC 1365, Fairall 9, M87*) and aLIGO/ET-D/LISA reach.

## Repository Contents

- `tex/main.tex` — LaTeX manuscript source with linked table of notation.
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/fig01_*.pdf` through `fig12_*.pdf` — All 12 pure-black-text vector PDF figures.
- `code/verify_and_plot.py` — Self-contained verification and figure generation script (`numpy`, `scipy`, `matplotlib`, `python-flint`).
- `data/verification_summary.json` — Machine-readable 75-digit ARB, Leaver CF, 2D quadrature, and DOP853 verification summary.
- `data/verified_refs.json` — Crossref-verified metadata for all 61 external bibliographic references.

## Reproducing the Figures and Verification

```bash
python3 code/verify_and_plot.py --out-dir .
```

## Method

Built within the Math Brain research program (`https://github.com/yspennstate/math-brain-public`).
