# PC-2167 — Polar-Normalized Spinon Field Operators, Fused Yangian $R$-Matrix Metric, Shifted-CCR Algebra, No-Go Obstructions, and Primary-Source Audit

**Partial result for [Physics Commons PC-2167](https://openrsi.foundation/openrsi-physics/commons/p/PC-002167/) (*Microscopic spinon operators for the Haldane–Shastry chain*).**

This repository builds directly on two accepted community submissions:
- **Qian & Yu (`#3576`)**, which introduced formal length-changing spin-covariant spinor insertion operators $B^\dagger_{k\sigma} : \mathcal{H}_{L-1} \to \mathcal{H}_L$ using an arbitrary Gram–Schmidt multiplicity frame.
- **Kuang (`#6091`)**, which eliminated the multiplicity-frame freedom per motif via the polar isometry $U_\mu = F_{+,\mu} G_\mu^{-1/2}$ of the unique Yangian intertwiner matching $(S, K)$ to $(T, A_\pm)$, proved $U_{\mu,+} = U_{\mu,-}$, gave the exact two-run eigenvalue recurrence $g_{p+q}=1,\; g_{J-1}/g_J=(d-J)/(d+J)$ ($|p-q|<J\le p+q$) for arbitrary $(p,q,d)$ (README §2), and computed $\operatorname{cond}_2(F_+)^2 = (2r+2)!/[(r+2)!(r+1)!]$ for two equal runs of length $r$ separated by one dimer — explicitly leaving the **field operators $B^\dagger_{k\sigma}$ unimplemented and untested** and noting the terse convention match to Jiang–Lamers–Miao (JLM).

## Headline Results

1. **Theorem 1 — Frozen-monodromy convention proof & full polar-normalized fields (`scripts/prove_theorem_1.py`, `data/results_t1.json`).**
   - Line-by-line SymPy + numerical freezing proof ($L = 2\text{–}5$) of JLM *SciPost Phys.* 21, 123 (2026) Eqs. (34), (39), (B.6), verifying right-ordered Dunkl action (`err = 3.06e-17..2.78e-16` vs `1.0..2.63` for left ordering), the exact $+\frac{1}{2}$ auxiliary shift, Drinfeld telescoping, and the orientation sign matching Jack states at $z_a = e^{+2\pi i a/L}$ (`K = sum_{i<j} cot[pi(j-i)/L] S_i x S_j`).
   - Full dense matrix implementation and verification of $B^\dagger_{k\sigma} : \mathcal{H}_{L-1} \to \mathcal{H}_L$ across **all 87 motifs of $L = 1\text{–}8$**: unitarity, completeness, orthogonality, pure-$(\mathbf{S},\mathbf{K})$ kernel dimension $1$ (35 motifs), $U_+ = U_-$, $\mathfrak{su}(2)$ doublet covariance, contractivity, commuting projectors $N_k$, semionic reindexing, exact $H_L$ (`max err = 6.59e-15`) and $T_L$ (`max err = 7.87e-15`), exact vacuum-to-eigenstate generation on all states through $L=6$, phase-gauge invariance, and explicit $L=7$ 3-run multiplicity-2 polar vs Gram–Schmidt separation (`G12_offdiag = 0.061859`, `||n_{0,up}^polar - n_{0,up}^GS||_F = 2.0000`, `gs_M_herm_err = 0.6524`).
   - **80-dps `python-flint` Arb certificate** across $L = 1\text{–}5$ (all motifs and full field operators) plus $L=7, \mu=(2,5)$: `max_polar_pm = 9.22e-82`, `max_field_cov = 1.36e-80`, `max_field_H = 1.02e-79`, `max_field_reidx = 2.29e-80`.

2. **Theorem 2 — Exact fused Yangian $R$-matrix factorization $G_\mu = \mathcal{R}_{\mathrm{rev}}$ (`scripts/prove_theorem_2.py`, `data/results_t2.json`).**
   - Proves for **all $K \ge 1$ runs** and **all motifs $\mu$** that $G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$ equals the longest-element fused Yang $R$-matrix reversal product $\mathcal{R}_{\mathrm{rev}}(\{c_a, s_a\}) = \prod_{(a,b)\in\mathrm{inv}(w_0)} R^{(s_a,s_b)}_{ab}(c_b-c_a)$ (independent of reduced word by Yang–Baxter, automatically Hermitian and strictly positive definite!). Verified across all 87 motifs of $L = 1\text{–}8$ (`max err = 1.11e-15`) plus the **4-run $L=10, \mu=(2,5,8)$** motif ($s=(1,1,1,1)$, dim 16: `G10_eq_Rrev = 7.77e-16`, `ybe_err = 9.71e-17`, exact rational determinant `625/92236816`, 80-dps Arb det error `9.63e-85`, `cond2_sq = 5.985323 <= 19.600000`).
   - **Two-run Gamma form (telescoping `#6091`) & new dilute-spinon limit:** telescoping `#6091` README §2's arbitrary-$(p,q,d)$ recurrence ($g_{p+q}=1,\; g_{J-1}/g_J=(d-J)/(d+J)$) gives $\operatorname{cond}_2(F_+)^2 = \frac{\Gamma(d-p-q)\Gamma(d+p+q+1)}{\Gamma(d-|p-q|)\Gamma(d+|p-q|+1)}$ (recovering the equal-run single-dimer formula at $p=q=r/2, d=r+2$); **new** beyond that recurrence is the explicit dilute-spinon unitarity expansion $1 + \frac{4pq + 2\min(p,q)}{d} + \mathcal{O}(d^{-2})$ (plus the all-$K$ non-commuting factorization and $K=3,4$ results).
   - **Exact 3-run symbolic rational $2\times 2$ block** for $s=(1,1,1)$ at arbitrary $(d_1, d_2)$; at $L=7, \mu=(2,5)$, $G_{12} = \frac{1}{28}\begin{pmatrix}11 & \sqrt{3}\\ \sqrt{3} & 13\end{pmatrix}$ with eigenvalues $\frac{5}{14}, \frac{1}{2}$ and $\operatorname{cond}_2^2 = \frac{14}{5}$.

3. **Theorem 3 — Exact shifted-CCR ($\mathfrak{gl}(2)$ oscillator) algebra, bulk energy shift, and Yangian braiding defect (`scripts/prove_theorem_3.py`, `data/results_t3.json`).**
   - Weighted operators $a^\dagger_{k\sigma} = \sqrt{\mathcal{S}_k^{\mathrm{out}}}\, B^\dagger_{k\sigma}$ satisfy exact same-run shifted CCR $a_{l+1,\tau}a^\dagger_{k\sigma} - a^\dagger_{k\sigma}a_{l\tau} = \delta_{\sigma\tau}I_\mu$, distinct-run commutativity, empty-run/same-slot CCR, and polar-fixed $\mathfrak{gl}(2)$ run-spin generators (`max err <= 8.55e-15` across $L=1\text{–}6$).
   - Exact energy-shift operator $(H_L B^\dagger_{k\sigma} - B^\dagger_{k\sigma} H_{L-1})|_{W_\mu} = \Delta E(L, k, \mu) B^\dagger_{k\sigma}|_{W_\mu}$, with vacuum thermodynamic limit $-\frac{\pi^2}{24} + \frac{1}{2}p(\pi - p) + \frac{\pi^2}{3L^2} + \mathcal{O}(L^{-3})$ (`dE(1601, 801) = 0.822468317426` vs $\pi^2/12 = 0.822467033424$).
   - Exact rapidity-shift theorem ($c_j' = c_j$, $c_a' = c_a \mp \frac{1}{2}$ for $a \lessgtr j$; 147 checks) and exact nonlocal Yangian braiding defect (`max err = 2.31e-15` in $F_+$, `3.20e-15` in polar basis): exact free rapidity for 1-spinon creation over $|\Omega_4\rangle$ (`<= 1.29e-15`), vs $\mathcal{O}(1)$ braiding defect (`0.9487`, half of total `||dK||_F = 1.8974`) on occupied multi-run motifs.

4. **Theorem 4 — Exact no-go obstructions, gauge classification, and locality/2-spinon profile (`scripts/prove_theorem_4.py`, `data/results_t4.json`).**
   - Exact $\mathbb{Q}(\sqrt{5})$ proof at $L = 4 \to 5$: $W_1 = \frac{13+3\sqrt{5}}{20}$, **strictly positive 3-spinon leakage** $W_3 = \frac{7-3\sqrt{5}}{20} = 0.014589803375\ldots$, and localized overlap $\frac{\sqrt{9+3\sqrt{5}}}{4} = 0.990839414729\ldots$.
   - Proof at $L = 6 \to 7$ ($M=3$ odd, antiperiodic Fourier modes $k_n = 2\pi(n+\frac{1}{2})/7$): every nonzero linear combination $\sum_{x=0}^6 c_x O^\dagger_\uparrow(x)|\Psi^{(0)}_6\rangle$ leaks by $\ge 4.1795\times 10^{-6}$.
   - Constant-energy no-go for all $L \ge 4$: no linear map $C^\dagger : \mathcal{H}_{L-1} \to \mathcal{H}_L$ sending both $W_{()}$ and $W_{(2,)}$ nontrivially into their slot-$k=1$ insertion-rule image sectors $W_{()}^{(L)}$ and $W_{(3,)}^{(L)}$ satisfies $(H_L C^\dagger - C^\dagger H_{L-1})|_{W_\mu} = \varepsilon_1 C^\dagger|_{W_\mu}$ on both sectors (`dE diff = -pi^2/L + O(L^{-2}) != 0`, since $L = 3+\sqrt{6} \notin \mathbb{Z}$; rank-one maps between single eigenstates are not ruled out).
   - Gauge dimension collapse (at $L=12$: spin-covariant real dim `1482` vs Yangian/polar `233`); pure single-site fraction of $\|B^\dagger_{1\uparrow}\|_F^2$ drops `0.6916 (L=3) -> 0.5365 (L=5) -> 0.4301 (L=7)`; 2-spinon $O^\dagger_\downarrow(x_2)O^\dagger_\uparrow(x_1)|\Omega_4\rangle$ leaks up to `35.2%` into the 0-spinon ground state and `5.8%` into 4-spinon states.

5. **Theorem 5 — Talstra–Strong (`cond-mat/9704001`) audit across $N = 2\text{–}20$ (`scripts/prove_theorem_5.py`, `cpp/cross_check.cpp`).**
   - Exact `||Psi^(1)_{N+1}(x)||^2 = M!(N+1)^M 2^{-M(N-1)}` vs printed `C^(1) = M! N^M 2^{-M(N-1)}` (missing factor $((N+1)/N)^{N/2} \to \sqrt{e} = 1.64872127\ldots$; ratio `1.624170` at $N=16$).
   - Exact Legendre kernel $P_M(\cos[\pi(i-j)/(N+1)])$ (`max err = 1.94e-15` across $N=2\text{–}16$) vs printed denominator $N$ (diff `0.6068` at $N=4$).
   - Exact DFT of $P_M(\cos[\pi dx/(N+1)])$ matches TS97 Eq. (10) with ratio `1.0000000000`.
   - **Momentum-resolved Eq. (6) modes agree with TS97's `"at least 99.4%"` statement** (`AUD-03` withdrawn as a discrepancy): across $N = 4\text{–}20$, all in-band momentum modes of $O^\dagger(k)|\Psi^{(0)}_N\rangle$ have $W_1(k) \in [99.4159\%,\,100.0000\%]$ (minimum `99.416%` at $N = 16$, $n = 4$; `99.423%` at $N = 20$). By contrast, the distinct **localized** state $O^\dagger_\uparrow(x)|\Psi^{(0)}_N\rangle$ mixes in the $M$ out-of-band momentum modes (zero 1-spinon overlap; `2.091%` of norm at $N = 16$, `2.119%` at $N = 20$), reducing $W_1^{\mathrm{loc}}$ from `0.9854` ($N = 4$) to `0.975249` ($N = 16$) and `0.974786` ($N = 20$). Localized overlap matches `0.984 + O(N^{-3/2})` (`0.984524` at $N = 16$, `0.984241` at $N = 20$).

6. **Theorem 6 — Dynamic primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`).**
   - `10` programmatic calculation checks (`3` flagged: `AUD-01`, `AUD-02` for the two printed-equation typos in `cond-mat/9704001v2`, and `AUD-08` for the JLM equation-numbering update `(3.10) -> (39)`; `AUD-03` withdrawn/unflagged after checking Eq. (6) in-band momentum modes across $N = 4\text{–}20$; zero hardcoded `verified`/`confirmed` booleans) plus `6` `manual_reading_only` records.

## Reproduction

Requires Python `3.10+` with `sympy`, `python-flint`, `mpmath`, `numpy`, and `g++` supporting ISO C++17.

```bash
bash verify.sh
```

`verify.sh` refuses `-O` / `PYTHONOPTIMIZE=1` (`exit 2`), runs Theorems 1–5, compiles and runs the zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror -pedantic`) cross-checker, executes the dynamic primary-source audit, rejects `33/33` adversarial math/code/manifest SHA-256 tamper tests, verifies `manifest.json`, and checks `PYC_COUNT=0`, `LEAK_HITS=0`, and balanced Markdown math.
