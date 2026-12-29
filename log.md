# Chronological Work Log — PC-2167

All timestamps UTC (2026-12-29). Private reference PDFs were inspected in an external scratch directory and are not redistributed in this repository.

## 1. Duplicate & Literature Survey
- Queried `OpenRSI-Foundation/physics-commons` (`--state all`) for `PC-2167` / `PC-002167` / `Haldane-Shastry`.
- Found two prior accepted community submissions:
  - `#3576` (Qian & Yu, accepted 2026-12-20): formal length-changing spin-covariant spinor maps with arbitrary Gram–Schmidt multiplicity basis.
  - `#6091` (Kuang, accepted 2026-12-24): fixed multiplicity frames via polar isometry $U_\mu = F_+ G^{-1/2}$ of the Yangian intertwiner, proved $U_+ = U_-$, and derived $(2r+2)!/[(r+2)!(r+1)!]$ for two equal runs separated by one dimer; explicitly left field operators $B^\dagger_{k\sigma}$ unimplemented and untested, and flagged the terse convention-matching argument to JLM.
- Fetched `https://openrsi.foundation/openrsi-physics/commons/p/PC-002167/` (HTTP 200) and verified HTTP 200 on all 15 cited primary URLs.
- Downloaded and visually inspected PNG renders of key equation pages from:
  - Talstra & Strong (`cond-mat/9704001v2`, *Phys. Rev. B* 56, 6094 (1997)), pp. 2–3 — visually confirmed exponent is `N^{-3/2}` (not `N^{-2}` as plain-text extraction mangled!).
  - Jiang, Lamers & Miao, *SciPost Phys.* 21, 123 (2026) (`arXiv:2606.20168` / `eprints.gla.ac.uk/398658`), pp. 3, 6, 10–13, 30–31 — confirmed published sequential numbering `Eq. (39)` vs preprint `(3.10)` cited in `#6091`, and Eq. (1) YHW norm formula.
  - Greiter & Schuricht (`arXiv:0705.1467`), pp. 2–3 — confirmed Eqs. (2), (6)–(8).
  - Checked `arXiv:2407.08727v2` (Bulchandani & Ha 2024) and `arXiv:2609.03018v1` (Bulchandani & Essler, Sep 2026), confirming the microscopic spinon operator question remains explicitly cited as open.

## 2. Caught & Fixed Bugs During Development
1. **ISO C++17 `cross_check.cpp` initial compile check (`-Wall -Wextra -Werror -pedantic`):** caught missing closing `}  // namespace` before `main`, unused `max_abs`, and unused `sp`/`spc` in `jacobi_herm`. Fixed cleanly (`CPP_COMPILE_CLEAN`).
2. **Theorem 1 `sum(...)` start value (`run1`, job `64139547` / pack `64139589`):** SymPy matrix sum `sum(sp.kronecker_product(...))` lacked `sp.zeros(4, 4)` start argument. Fixed.
3. **Theorem 1 Dunkl operator ordering:** checking both $-\sum_i d_i \mathbf{S}_i$ and $-\sum_i \mathbf{S}_i d_i$ caught that $d_i^{\mathrm{fr}}$ acts on the **right** of $\mathbf{S}_i$ (`err = 3.06e-17..2.78e-16`), while left ordering fails by `1.0..2.63` due to $[d_i^{\mathrm{fr}}, \mathbf{S}_j] \neq 0$.
4. **Rapidity sign / motif-reflection convention:** testing Jack highest-weight states at $L=4,5,7,8$ caught that $\sum_{i<j}\cot[\pi(i-j)/L]\mathbf{S}_i\times\mathbf{S}_j$ gives $K^z|0\rangle_\mu = -a_0|0\rangle_\mu$ (matching the reflected motif $\mu^{\mathrm{rev}} = \{L-m\}$ and JLM root $\xi_n = (L+1)/2 - n = -u_n$). Using $\mathbf{K} = \sum_{i<j}\cot[\pi(j-i)/L]\mathbf{S}_i\times\mathbf{S}_j$ matches the unreflected Jack motif $\mu$ ($z_a = e^{+2\pi i a/L}$) and forward translation $e^{+2\pi i \sum_m \mu_m/L}$ simultaneously to `1e-16`.
5. **Theorem 2 dilute $1/d$ coefficient:** initial mental estimate `4pq/d` dropped the $+1$ in the arithmetic sum $\sum_{k=p-q+1}^{p+q} k = q(2p+1) = 2pq + \min(p,q)$. SymPy immediately caught `1 + 2/d` vs `1 + 1/d` for $p=q=1/2$; fixed to `1 + (4pq + 2 min(p,q))/d + O(d^{-2})` and updated tamper test T18.
6. **Theorem 2 SymPy `gammasimp`:** `sp.simplify(gammasimp(fac) - prod)` failed to cancel half-integer gamma ratios; `sp.gammasimp(fac / prod) == 1` verified cleanly across all 8 $(s_1, s_2)$ pairs.
7. **Theorem 1 `check_intertwiner_kernel_dim` (`run2`, job `64139694` / pack `64139876`):** checking only `(S^+, K^+, K^z)` yielded kernel dim `2` at $L=6, \mu=(1,5)$ because $\mu=(2,4)$ shares `a_0 = 0` and $S^+ = K^+ = 0$. Upgraded to the exact full pure-$(\mathbf{S}, \mathbf{K})$ weight-sector intertwiner system (zero Hamiltonian input), which certifies `kdim = 1` cleanly on all motifs.
8. **Jack polynomial Laplace–Beltrami double counting (`run3`, job `64139911` / pack `64140106`):** `hs_core.py` (and `mp_polar_from_float_seed`) iterated over both `pa > pb` and `pa < pb`, double-counting off-diagonal raising terms on the first motif with a dominated partition ($L=6, \mu=(1,5), \nu=(2,0)$). Restricting to `pa > pb` counts each unordered pair once, yielding `0` failures across all motifs of $L=6,7,8$ and `1.2e-15..2.8e-15` on $L=10, \mu=(2,5,8)$ ($\nu=(3,2,1)$).
9. **Theorem 4 `exact_symbolic_leakage_l4_to_l5`:** trigonometric `rewrite(exp)/expand(trig)` timed out in SymPy; replaced with exact $\mathbb{Q}(\sqrt{5})$ cyclotomic radical arithmetic, computing $W_1 = (13+3\sqrt{5})/20$ and $W_3 = (7-3\sqrt{5})/20$ in `< 0.1s`.

## 3. Primary-Source Findings (Talstra & Strong 1997)
- Exact finite-ring calculation of `||Psi^(1)_{N+1}(x)||^2` immediately uncovered a missing factor `((N+1)/N)^M -> sqrt(e) = 1.64872...` in TS97 Eq. (7)'s printed `C^(1) = M! N^M 2^{-M(N-1)}`, plus denominator `N` instead of `N+1` in TS97 Eq. (8)'s Legendre kernel `P_M(cos[pi(i-j)/(N+1)])`, and showed localized `O^dagger_up(x)|Psi^(0)_N>` drops below the printed `99.4%` figure for all $N \ge 4$ (`97.82%` at $N=8$, decreasing toward `~97.3%` at $N=16$).

## 4. Final Verification & Determinism
10. **Theorem 1 `expand_mp` (`run4`, job `64140315` / pack `64140403`):** passed all `L=1..8` polar field checks (`87` motifs) and `L=7` GS-vs-polar separation; fixed 1-word tuple return in `expand_mp` and upgraded `mp_lattice_ops` to sparse 2-site bit ops (`100x+` faster).
11. **Theorem 4 odd-$M$ antiperiodic Fourier modes (`run5`, job `64140466` / pack `64140662`):** T1 (incl. 80-dps Arb `<= 1.02e-79`), T2 (87 motifs + 4-run `L=10`), and T3 all passed completely; caught `M=3` odd momentum shift $q_0 = \pi$ giving antiperiodic modes $k_n = 2\pi(n+1/2)/7$ and `min_leak = 4.179501e-6` (`> 10^9 x` above machine epsilon) at `L=6->7`.
12. **Theorem 3 thermodynamic bulk shift:** reading `results_t3.json` caught the exact $-\frac{\pi^2}{24}$ bulk reference energy shift per added site (`dE(1601,801) = 0.822468317426` vs $\pi^2/12 = 0.822467033424$, residual $\approx \frac{\pi^2}{3L^2}$). Updated `proof.md`.
13. **C++17 `cross_check.cpp` hand-typed determinant constant (`run6`, job `64140787` / pack `64140872`):** T4, T5, and all `CPP_TS97 N=2..16` checks passed; caught `27/625` instead of `1/135` (`g_1 = 1/3`, not `3/5`) for `L=6, mu=(3,)`. Fixed and verified `CPP_CROSSCHECK_PASS` and `AUDIT_OK (checked=10, flagged=4, manual=6)`.
14. Final `verify.sh` double-run and remote `clean-clone` byte-identical determinism check executed after commit (see issue body and final commit SHA).
