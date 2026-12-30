# Exact Polar-Normalized Spinon Field Operators, Fused Yangian $R$-Matrix Metric Factorization, Shifted-CCR Algebra, No-Go Obstructions, and Primary-Source Audit for the Haldane–Shastry Chain

**Partial result for Physics Commons [`PC-2167`](https://openrsi.foundation/openrsi-physics/commons/p/PC-002167/).** This work builds directly on two accepted community results:
- **Qian & Yu (`#3576`)**, which constructed formal length-changing spin-covariant spinor insertion operators $B^\dagger_{k\sigma} : \mathcal{H}_{L-1} \to \mathcal{H}_L$ using an arbitrary Gram–Schmidt multiplicity frame per motif $\mu$, giving the spin-summed slot projector $N_k = \sum_\sigma B^\dagger_{k\sigma} B_{k\sigma}$, reindexing law, and additive Hamiltonian $H_L$.
- **Kuang (`#6091`)**, which eliminated the multiplicity-frame freedom via the polar isometry $U_\mu = F_{+,\mu} G_\mu^{-1/2}$ ($G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$) of the unique Yangian intertwiner matching lattice $(S, K)$ to ordered evaluation representation $(T, A_\pm)$, proved $U_{\mu,+} = U_{\mu,-}$, gave the exact two-run eigenvalue recurrence $g_{p+q}=1,\; g_{J-1}/g_J = (d-J)/(d+J)$ ($|p-q|<J\le p+q$) for arbitrary $(p,q,d)$ (`#6091` README §2), and computed the squared condition number $(2r+2)!/[(r+2)!(r+1)!]$ for two equal runs of length $r$ separated by one dimer — while explicitly leaving the **field operators $B^\dagger_{k\sigma}$ unimplemented and untested**, the **convention match to JLM terse**, and **multi-run ($K \ge 3$) metric structure, operator algebra, real-space locality, and Talstra–Strong comparison open**.

We do **not** claim a canonical quasi-local real-space spinon creation operator, and we prove rigorous no-go obstructions explaining why pure site insertion and insertion-rule-preserving constant-energy shifting on both $W_{()}$ and $W_{(2,)}$ fail.

---

## Conventions

Take $L$ spin-$1/2$ moments on a periodic ring with $J = 1$, $\hbar = 1$, unit lattice spacing, sites $1, \dots, L$ (0-indexed $0, \dots, L-1$), and Hamiltonian
$$
H_L = \left(\frac{\pi}{L}\right)^2 \sum_{1 \le x < y \le L} \frac{\mathbf{S}_x \cdot \mathbf{S}_y}{\sin^2[\pi(x-y)/L]}.
$$
Computational basis bit convention: bit $i = 0$ is spin $\uparrow$ ($S_i^z = +\frac{1}{2}$), bit $i = 1$ is spin $\downarrow$ ($S_i^z = -\frac{1}{2}$). A motif $\mu = (\mu_1 < \dots < \mu_M)$ consists of non-overlapping dimer starts ($\mu_{a+1} \ge \mu_a + 2$, $1 \le \mu_a \le L - 1$). The uncovered singles split into $M+1$ runs (possibly empty) of lengths $s_0, \dots, s_M$ with $2M + \sum_{j=0}^M s_j = L$, and mean shifted slot centers
$$
c_j = 2j + \sum_{a<j} s_a + \frac{s_j}{2} - \frac{L}{2}.
$$
On the auxiliary space $W_\mu = \bigotimes_{j : s_j > 0} \mathrm{Sym}^{s_j}\mathbb{C}^2$ (ordered by increasing $j$), let $\mathbf{T}_j$ be the ordinary spin-$s_j/2$ generator on run $j$, $\mathbf{T} = \sum_j \mathbf{T}_j$, and
$$
\mathbf{A}_\pm = \sum_j c_j \mathbf{T}_j \pm i \sum_{j<k} \mathbf{T}_j \times \mathbf{T}_k.
$$
On the physical ring, define total spin $\mathbf{S} = \sum_{i=1}^L \mathbf{S}_i$ and rapidity generator
$$
\mathbf{K} = \sum_{1 \le i < j \le L} \cot\!\left[\frac{\pi(j-i)}{L}\right] \mathbf{S}_i \times \mathbf{S}_j = -\sum_{1 \le i < j \le L} \cot\!\left[\frac{\pi(i-j)}{L}\right] \mathbf{S}_i \times \mathbf{S}_j.
$$
This sign choice pairs directly with the Jack highest-weight seed evaluated at $z_a = e^{+2\pi i a/L}$ (matching `#3576`) and the forward translation eigenvalue $e^{+2\pi i \sum_m \mu_m / L}$ with zero motif reflection.

---

## Theorem 1 — Frozen-Monodromy Convention Proof and Full Polar-Normalized Spinon Field Operators

**Part 1 (Line-by-line frozen-monodromy expansion).**
In Jiang, Lamers & Miao, *SciPost Phys.* 21, 123 (2026) (`arXiv:2606.20168`, published sequential numbering), the rational $R$-matrix is $R_{ai}(x) = x + P_{ai} = x + \frac{1}{2} I + \boldsymbol{\sigma}_a \cdot \mathbf{S}_i$, so Eq. (39) gives the frozen monodromy
$$
\widetilde{M}_a(x) = \prod_{i=1}^L \left(x + d_i - \tfrac{1}{2} + P_{ai}\right) = \prod_{i=1}^L \left(x + d_i + \boldsymbol{\sigma}_a \cdot \mathbf{S}_i\right),
$$
where the Cherednik–Dunkl operators (Eq. (34)) act on the fermionic subspace $s_{ij} = -P_{ij}$ via $(1 - s_{ij}) = (1 + P_{ij})$ and freeze at $z_k = e^{2\pi i k/L}$ to
$$
d_i^{\mathrm{fr}} = \frac{L+1-2i}{2} - \sum_{j<i} \frac{z_i}{z_j - z_i}(1+P_{ij}) + \sum_{j>i} \frac{z_j}{z_i - z_j}(1+P_{ij}).
$$
Using the exact trigonometric identity (SymPy-verified)
$$
\frac{z_j}{z_i - z_j} = \frac{1}{e^{2i\theta_{ij}} - 1} = -\frac{1}{2} - \frac{i}{2}\cot\theta_{ij}, \qquad \theta_{ij} = \frac{\pi(i-j)}{L},
$$
together with $(\mathbf{S}_i - \mathbf{S}_j) P_{ij} = -2i\,\mathbf{S}_i \times \mathbf{S}_j$ (SymPy-verified on $\mathbb{C}^2 \otimes \mathbb{C}^2$) and the vanishing row sum $\sum_{j \neq i} \cot\theta_{ij} = 0$, the pair contribution to $-\sum_i \mathbf{S}_i d_i^{\mathrm{fr}} + i \sum_{i<j} \mathbf{S}_i \times \mathbf{S}_j$ (with $d_i^{\mathrm{fr}}$ acting on the **right** of $\mathbf{S}_i$) simplifies identically to
$$
-\sum_i \mathbf{S}_i d_i^{\mathrm{fr}} + i\sum_{i<j} \mathbf{S}_i \times \mathbf{S}_j = \sum_{i<j} \cot\!\left[\frac{\pi(i-j)}{L}\right] \mathbf{S}_i \times \mathbf{S}_j = -\mathbf{K}.
$$
Crucially, operator ordering matters: reversing the product to $-\sum_i d_i^{\mathrm{fr}} \mathbf{S}_i + i \sum_{i<j} \mathbf{S}_i \times \mathbf{S}_j$ fails by $\mathcal{O}(1)$ for $L \ge 2$ because $[d_i^{\mathrm{fr}}, \mathbf{S}_j] \neq 0$. Moreover, the sign $-\mathbf{K}$ matches the JLM root convention $\xi_n = \frac{L+1}{2} - n = -u_n$ (Eq. (B.6)), while under ring reflection $i \mapsto L + 1 - i$ we have $\mathbf{S} \mapsto \mathbf{S}$ and $\mathbf{K} \mapsto -\mathbf{K}$, sending motif $\mu \mapsto \mu^{\mathrm{rev}} = \{L - m : m \in \mu\}$ and $\mathbf{A}_+ \leftrightarrow \mathbf{A}_-$.

For the auxiliary ordered evaluation monodromy $L_a(x) = \prod_j \big(x + \frac{1}{2} - c_j + \boldsymbol{\sigma}_a \cdot \mathbf{T}_j\big) = I + M_1 x^{-1} + M_2 x^{-2} + \cdots$, the scalar part of $M_1$ is $M_{1,\mathrm{scal}} = \sum_j (\frac{1}{2} - c_j)$ and its vector part is $\mathbf{T}$. The scalar-shift-invariant combination
$$
\mathbf{M}_{2,\mathrm{vec}} - M_{1,\mathrm{scal}}\mathbf{M}_{1,\mathrm{vec}} + \tfrac{1}{2}\mathbf{M}_{1,\mathrm{vec}} = \sum_j c_j \mathbf{T}_j + i \sum_{j<k} \mathbf{T}_j \times \mathbf{T}_k = \mathbf{A}_+
$$
(SymPy-verified) eliminates the $\frac{1}{2}$ shift and yields a highest-to-lowest diagonal eigenvalue ratio on each run of length $s_j$ that telescopes exactly to $\prod_{n \in \mathrm{run}_j} (x + 1 + \xi_n)/(x + \xi_n)$ with $\xi_n = \frac{L+1}{2} - n = -u_n$.

**Part 2 (Polar-normalized field operators and full-matrix verification).**
For each motif $\mu$, let $F_{\pm,\mu} : W_\mu \to \mathcal{H}_L$ satisfy $\mathbf{S} F_{\pm,\mu} = F_{\pm,\mu}\mathbf{T}$, $\mathbf{K} F_{\pm,\mu} = F_{\pm,\mu}\mathbf{A}_\pm$, normalized so $F_{\pm,\mu}|\mathrm{all\text{-}up}\rangle = |0\rangle_\mu$ has unit norm and positive-real first nonzero spin-string entry. (Note: the pure-$(\mathbf{S},\mathbf{K})$ linear system has kernel dimension $1$ with zero Hamiltonian input, verified explicitly across $L \le 6$ and $L=7$ 3-run motifs.) Define $G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$ and the polar isometry $U_\mu = F_{+,\mu} G_\mu^{-1/2}$. Because $\mathbf{A}_-^a = (\mathbf{A}_+^a)^\dagger$ and $\mathbf{K}^a$ is Hermitian, $F_{-,\mu}^\dagger F_{+,\mu}$ commutes with $(\mathbf{T}, \mathbf{A}_+)$ and equals $I$ by Schur's lemma and the matched simple highest line, giving $F_{-,\mu} = F_{+,\mu} G_\mu^{-1}$ and $F_{-,\mu}(F_{-,\mu}^\dagger F_{-,\mu})^{-1/2} = U_\mu$.

Define the polar-normalized creation operators $B^\dagger_{k\sigma} : \mathcal{H}_{L-1} \to \mathcal{H}_L$ ($k = 1, \dots, L$, $\sigma \in \{\uparrow, \downarrow\}$) by
$$
B^\dagger_{k\sigma} = \sum_{\mu \text{ legal for } k} U_{\mu'} \iota_{j,\sigma} U_\mu^\dagger, \qquad
\iota_{j,\sigma}|n\rangle = \sqrt{\frac{n_{j\sigma}+1}{s_j+1}}\,|n + e_{j\sigma}\rangle,
$$
where $\mu'$ shifts dimers $\ge k$ right by $1$ and inserts a single into run $j$ (number of dimers $< k$), and $B_{k\sigma} = (B^\dagger_{k\sigma})^\dagger$. We build and certify these full dense matrices across $L = 1, \dots, 8$ (and in certified 80-dps `python-flint` Arb for $L = 1, \dots, 5$ plus $L=7$, $\mu=(2,5)$):
- Unitarity, completeness $\sum_\mu U_\mu U_\mu^\dagger = I_L$, mutual orthogonality, polar equality $U_+ = U_-$, and $F_- G = F_+$.
- Full matrix $\mathfrak{su}(2)$ doublet covariance $[S^a, B^\dagger_{k\sigma}] = \sum_\tau (\sigma^a/2)_{\tau\sigma} B^\dagger_{k\tau}$ and contractivity $\|B^\dagger_{k\sigma}\|_2 \le 1$.
- Commuting orthogonal slot projectors $N_k = \sum_\sigma B^\dagger_{k\sigma} B_{k\sigma}$.
- Exact semionic reindexing $B^\dagger_{l+1,\tau} B^\dagger_{k\sigma} = B^\dagger_{k\sigma} B^\dagger_{l\tau}$ ($k \le l$).
- Exact free-semion Hamiltonian and translation identities
$$
H_L = -\frac{\pi^2(L^2+5)}{24L} I + \frac{\pi^2}{L^2}\sum_{k=1}^L F_L(k) N_k, \qquad
T_L = \exp\!\left(i\frac{\pi L}{2} - i\frac{\pi}{L}\sum_{k=1}^L \left(k - \tfrac{1}{2}\right) N_k\right),
$$
with $F_L(k) = \frac{1}{2}\big[(k-\frac{1}{2})(L-k+\frac{1}{2}) + \frac{1}{4}\big]$.
- Exact vacuum-to-eigenstate generation from the even paired vacua $|\Omega_{2M}\rangle$ with amplitude $\prod_j \binom{s_j}{t_j}^{-1/2}$ on every eigenstate for $L \le 6$.
- Phase-gauge invariance of $N_k$ and $B^\dagger_{k\sigma} B_{k\tau}$ under $U_\mu \mapsto e^{i\phi_\mu} U_\mu$.
- On the 3-run multiplicity-2 motif $L=7$, $\mu=(2,5)$ ($s=(1,1,1)$, $c=(-3,0,3)$, two $J=\frac{1}{2}$ doublets), the Gram–Schmidt frame of `#3576` fails positive definiteness of $U^\dagger F_+$ and rotates the run occupation $n_{0\uparrow}$, while polar normalization uniquely fixes the $2\times 2$ frame.

---

## Theorem 2 — Exact Fused Yangian $R$-Matrix Factorization of the Polar Metric $G_\mu$

**Statement.** For every Haldane–Shastry motif $\mu$ with $K \ge 1$ nonempty runs of spins $p_a = s_a/2$ and strictly ordered centers $c_1 < \dots < c_K$ (satisfying $c_b - c_a \ge p_a + p_b + 2$), the Gram matrix $G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$ equals the longest-element fused Yang $R$-matrix reversal product:
$$
G_\mu = \mathcal{R}_{\mathrm{rev}}(\{c_a, s_a\}) = \prod_{(a,b)\,\in\,\mathrm{inv}(w_0)} R^{(s_a, s_b)}_{ab}(c_b - c_a),
$$
where each pairwise fused rational $R$-matrix on $\mathrm{Sym}^{s_a}\mathbb{C}^2 \otimes \mathrm{Sym}^{s_b}\mathbb{C}^2$ has spectral decomposition (Kulish–Reshetikhin–Sklyanin 1981)
$$
R^{(s_a, s_b)}(u) = \sum_{J = |p_a - p_b|}^{p_a + p_b} \left(\prod_{k=J+1}^{p_a + p_b} \frac{u - k}{u + k}\right) P_J.
$$

**Proof.** Each factor $R^{(s_a, s_b)}(c_b - c_a)$ intertwines the adjacent ordered evaluation monodromy product $L_a(x; c_a) L_b(x; c_b) \mapsto L_b(x; c_b) L_a(x; c_a)$ and fixes the highest-weight state $J = p_a + p_b$ with eigenvalue $+1$. Along any reduced word for the longest permutation $w_0 \in S_K$, the product $\mathcal{R}_{\mathrm{rev}}$ therefore satisfies $\mathcal{R}_{\mathrm{rev}} \mathbf{T} = \mathbf{T} \mathcal{R}_{\mathrm{rev}}$, $\mathcal{R}_{\mathrm{rev}} \mathbf{A}_+ = \mathbf{A}_- \mathcal{R}_{\mathrm{rev}}$, and $\mathcal{R}_{\mathrm{rev}}|\mathrm{all\text{-}up}\rangle = |\mathrm{all\text{-}up}\rangle$. Since $G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$ satisfies the exact same three conditions (as $F_- = F_+ G_\mu^{-1}$ and $g_{p+q+\dots} = 1$), irreducibility of $W_\mu$ and Schur's lemma yield $G_\mu = \mathcal{R}_{\mathrm{rev}}$. Moreover, by the Yang–Baxter equation, $\mathcal{R}_{\mathrm{rev}}$ is independent of the choice of reduced word for $w_0$; reversing a reduced word takes the Hermitian adjoint (since each $R^{(s_a,s_b)}(u)$ is Hermitian for real $u > p_a + p_b$), explaining why $\mathcal{R}_{\mathrm{rev}}$ is automatically Hermitian for all $K$. Positivity of $G_\mu = F_{+,\mu}^\dagger F_{+,\mu}$ then implies that $\mathcal{R}_{\mathrm{rev}}$ is strictly positive definite on every Haldane–Shastry motif (a non-trivial spectral fact for $K \ge 3$ where pairwise factors do not commute).

**Corollaries.**
1. **Two-run Gamma form (telescoping `#6091`) and new dilute-spinon unitarity limit.** Kuang (`#6091`, README §2) already established the exact two-run eigenvalue recurrence $g_{p+q} = 1$, $g_{J-1}/g_J = (d-J)/(d+J)$ ($|p-q| < J \le p+q$) for arbitrary $p = s_1/2, q = s_2/2$ and arbitrary separation $d = c_2 - c_1 \ge p + q + 2$, as well as the equal-run single-dimer condition number $(2r+2)!/[(r+2)!(r+1)!]$ at $p = q = r/2, d = r + 2$. Telescoping `#6091`'s recurrence yields the compact Gamma-function rewrite
$$
g_J = \frac{\Gamma(d-J)\,\Gamma(d+J+1)}{\Gamma(d-p-q)\,\Gamma(d+p+q+1)}, \qquad
\operatorname{cond}_2(F_+)^2 = \frac{\Gamma(d-p-q)\,\Gamma(d+p+q+1)}{\Gamma(d-|p-q|)\,\Gamma(d+|p-q|+1)}.
$$
**New beyond `#6091`'s recurrence** (alongside the all-$K$ non-commuting factorization above and the $K=3,4$ results below) is the explicit large-$d$ asymptotic expansion giving the dilute-spinon unitarity law
$$
\operatorname{cond}_2(F_+)^2 = 1 + \frac{4pq + 2\min(p,q)}{d} + \mathcal{O}(d^{-2}) \xrightarrow{d\to\infty} 1
$$
(verified symbolically via SymPy `gammasimp` and series expansion across 8 $(s_1, s_2)$ spin pairs).
2. **Exact all-$K$ determinant factorization and submultiplicative bound.** Multiplicativity of the determinant and submultiplicativity of the operator norm give
$$
\det G_\mu = \prod_{1\le a < b \le K} \left[\det R^{(s_a,s_b)}(c_b - c_a)\right]^{\prod_{c\neq a,b}(s_c+1)}, \qquad
\operatorname{cond}_2(F_+)^2 \le \prod_{1\le a < b \le K} \operatorname{cond}_2\!\left(R^{(s_a,s_b)}(c_b - c_a)\right).
$$
3. **Exact 3-run rational multiplicity-2 block.** For $s = (1,1,1)$ with arbitrary separations $(d_1, d_2)$ and $d_{13} = d_1 + d_2$, SymPy computes $\mathcal{R}_{\mathrm{rev}} = R_{12}(d_1) R_{13}(d_{13}) R_{23}(d_2) = R_{23}(d_2) R_{13}(d_{13}) R_{12}(d_1)$ exactly in closed rational form, verifies $\mathcal{R}_{\mathrm{rev}} \mathbf{A}_+ = \mathbf{A}_- \mathcal{R}_{\mathrm{rev}}$, and yields the explicit non-diagonal $2\times 2$ block in the $J=\frac{1}{2}$ coupled basis with determinant $\frac{d_1-1}{d_1+1}\frac{d_2-1}{d_2+1}\frac{d_{13}-1}{d_{13}+1}$ (eigenvalues $5/14$ and $1/2$ at $L=7, \mu=(2,5)$). We also verify the 4-run $L=10$, $\mu=(2,5,8)$ ($s=(1,1,1,1)$, dim $16$) metric in exact rational arithmetic, 80-dps Arb, direct lattice $F_+^\dagger F_+$, and ISO C++17.

---

## Theorem 3 — Exact Shifted-CCR ($\mathfrak{gl}(2)$ Oscillator) Algebra, Finite-Size Energy Shift, and Yangian Braiding Defect

1. **Exact shifted-CCR algebra.** Define the run-length-weighted creation/annihilation operators $a^\dagger_{k\sigma} = \sqrt{\mathcal{S}_k^{\mathrm{out}}}\, B^\dagger_{k\sigma}$ and $a_{k\tau} = B_{k\tau} \sqrt{\mathcal{S}_k^{\mathrm{out}}}$ on $\mathcal{F} = \bigoplus_{L=0}^\infty \mathcal{H}_L$, where $\mathcal{S}_k^{\mathrm{out}}$ is the length of the run containing output slot $k$. Acting on any motif $\mu$ of length $L$, for $1 \le k \le l \le L$:
   - **Same nonempty run $j$** ($k$ legal in run $j$, $l$ single in run $j$):
     $$
     a_{l+1,\tau} a^\dagger_{k\sigma} - a^\dagger_{k\sigma} a_{l\tau} = \delta_{\sigma\tau}\, I_\mu,
     $$
     equivalently $(s_j + 1) B_{l+1,\tau} B^\dagger_{k\sigma} - s_j B^\dagger_{k\sigma} B_{l\tau} = \delta_{\sigma\tau}\, I_\mu$.
   - **Distinct runs** ($j_k \neq j_l$): $a_{l+1,\tau} a^\dagger_{k\sigma} = a^\dagger_{k\sigma} a_{l\tau}$ and $B_{l+1,\tau} B^\dagger_{k\sigma} = B^\dagger_{k\sigma} B_{l\tau}$.
   - **Same slot / empty run**: $a_{k\tau} a^\dagger_{k\sigma} - a^\dagger_{k\sigma} a_{k\tau} = \delta_{\sigma\tau}\, I_\mu$ whenever $k$ is a single slot or a legal gap of an empty run ($s_j = 0$).
   - **Exact polar-fixed $\mathfrak{gl}(2)$ run algebra**: $T_j^a = \sum_{k \in \mathrm{run}_j, \sigma,\tau} B^\dagger_{k\sigma} (\sigma^a/2)_{\sigma\tau} B_{k\tau}$ recovers the ordered Yangian evaluation spins $U_\mu T_j^a U_\mu^\dagger$, obeying $[T_j^a, T_l^b] = i\delta_{jl}\varepsilon_{abc} T_j^c$.

2. **Exact energy-shift operator and thermodynamic limit.** Acting on motif $\mu$ of length $L-1$ (with legal gap $k$ creating $\mu'$),
   $$
   (H_L B^\dagger_{k\sigma} - B^\dagger_{k\sigma} H_{L-1})|_{W_\mu} = \Delta E(L, k, \mu)\, B^\dagger_{k\sigma}|_{W_\mu},
   $$
   where $\Delta E(L, k, \mu) = E_{\mathrm{ref}}(L) - E_{\mathrm{ref}}(L-1) + g_L F_L(k) + \sum_{s \in \mathrm{singles}(\mu)} \big[g_L F_L(s + \mathbf{1}_{s \ge k}) - g_{L-1} F_{L-1}(s)\big]$. At fixed momentum $p = \pi(k-\frac{1}{2})/L$ over the even vacuum, adding one site shifts the bulk reference energy $E_{\mathrm{ref}}(L) - E_{\mathrm{ref}}(L-1) = -\frac{\pi^2}{24} + \frac{5\pi^2}{24 L(L-1)}$, giving the exact thermodynamic limit
   $$
   \Delta E(L, k, \mu_{\mathrm{vac}}) = -\frac{\pi^2}{24} + \frac{1}{2} p(\pi - p) + \frac{\pi^2}{3L^2} + \mathcal{O}(L^{-3}),
   $$
   e.g. $\Delta E(1601, 801, \mu_{\mathrm{vac}}) = 0.822468317426$ vs $\frac{\pi^2}{12} = 0.822467033424$ at $p = \frac{\pi}{2}$ (residual $1.284\times 10^{-6} \approx \frac{\pi^2}{3 \cdot 1601^2}$).

3. **Exact Yangian rapidity-shift and braiding-defect law.** Inserting a single into run $j$ leaves $c_j$ **strictly invariant** while shifting all other run centers by $\pm\frac{1}{2}$:
   $$
   c_a' = c_a - \tfrac{1}{2}\ (a < j), \qquad c_j' = c_j, \qquad c_a' = c_a + \tfrac{1}{2}\ (a > j).
   $$
   Consequently, in the $F_+$ basis $\widetilde{B}^\dagger_{k\sigma} = F_{+,\mu'}\iota_{j,\sigma} F_{+,\mu}^{-1}$,
   $$
   \left(\mathbf{K}_L \widetilde{B}^\dagger_{k\sigma} - \widetilde{B}^\dagger_{k\sigma} \mathbf{K}_{L-1}\right) F_{+,\mu}
   = F_{+,\mu'}\left[ c_j \sum_\tau \left(\tfrac{\boldsymbol{\sigma}}{2}\right)_{\tau\sigma}\iota_{j,\tau} + \iota_{j,\sigma}\tfrac{\mathbf{T}_{>j} - \mathbf{T}_{<j}}{2} + i\sum_\tau \iota_{j,\tau}\!\left(\mathbf{T}_{<j} \times \left(\tfrac{\boldsymbol{\sigma}}{2}\right)_{\tau\sigma} + \left(\tfrac{\boldsymbol{\sigma}}{2}\right)_{\tau\sigma} \times \mathbf{T}_{>j}\right) \right].
   $$
   Thus:
   - Whenever $\mathbf{T}_{<j} = \mathbf{T}_{>j} = 0$ (all single-run motifs and exact 1-spinon creation over any even vacuum $|\Omega_{2M}\rangle$), the operator obeys the exact free-spinon rapidity law $\mathbf{K}_L B^\dagger_{k\sigma} - B^\dagger_{k\sigma} \mathbf{K}_{L-1} = c_k \sum_\tau (\boldsymbol{\sigma}/2)_{\tau\sigma} B^\dagger_{k\tau}$.
   - Whenever spectator runs are occupied, the nonlocal braiding term is strictly $\mathcal{O}(1)$ nonzero even though $H_L$ is strictly additive. In the polar basis $U_\mu = F_{+,\mu} G_\mu^{-1/2}$, the exact defect is dressed by $G_{\mu'}^{1/2} A'_{+,\mu'} G_{\mu'}^{-1/2} \iota_{j,\sigma} - \iota_{j,\sigma} G_\mu^{1/2} A_{+,\mu} G_\mu^{-1/2}$.

---

## Theorem 4 — Exact No-Go Obstructions, Gauge Classification, and Locality / Two-Spinon Analysis

1. **Exact $\mathbb{Q}(\sqrt{5})$ non-exactness of Talstra–Strong pure site insertion ($L = 4 \to 5$).** Evaluating $|\Psi^{(0)}_4\rangle$ ($\|\Psi^{(0)}_4\|^2 = 3$) and the exact 1-spinon basis $\{|\Psi^{(1)}_5(x)\rangle\}$ ($\|\Psi^{(1)}_5(x)\|^2 = \frac{25}{32}$, out-of-band Fourier modes $n = 2, 3$ identically zero) in exact $\mathbb{Q}(\sqrt{5})$ radical arithmetic yields:
   $$
   W_1(4 \to 5) = \frac{13 + 3\sqrt{5}}{20}, \qquad W_3(4 \to 5) = \frac{7 - 3\sqrt{5}}{20} > 0 \quad (7^2 = 49 > 45 = (3\sqrt{5})^2),
   $$
   with in-band mode weights $w_0 = \frac{3}{10}$, $w_1 = w_4 = \frac{7 + 3\sqrt{5}}{40}$, and exact single-state localized overlap squared $\frac{9 + 3\sqrt{5}}{16}$.
2. **No exact linear combination at $L = 6 \to 7$.** Because $|\Psi^{(0)}_6\rangle$ ($M=3$, odd) carries momentum $\pi$, the insertion states $O^\dagger_\uparrow(x)|\Psi^{(0)}_6\rangle$ diagonalize in the antiperiodic Fourier modes $k_n = 2\pi(n+\frac{1}{2})/7$: three modes lie outside the 1-spinon band (`leak = 1`), two leak by `3.059e-3`, and two leak by `4.180e-6`. Every nonzero superposition $\sum_{x=0}^6 c_x O^\dagger_\uparrow(x)|\Psi^{(0)}_6\rangle$ therefore has strictly positive leakage $\ge 4.180 \times 10^{-6}$ (more than $10^9\times$ above machine precision).
3. **No constant-energy shift for slot-$k=1$ insertion maps active on both $W_{()}$ and $W_{(2,)}$.** Let $W_\mu \subset \mathcal{H}_{L-1}$ and $W_{\mu'}^{(L)} \subset \mathcal{H}_L$ denote the exact motif eigenspaces of $H_{L-1}$ and $H_L$. Fix any $L \ge 4$ and let $C^\dagger : \mathcal{H}_{L-1} \to \mathcal{H}_L$ be **any** linear operator that respects the slot-$k=1$ insertion rule on the two legal input motifs $\mu_0 = ()$ and $\mu_1 = (2,)$ — namely $C^\dagger(W_{()}) \subseteq W_{()}^{(L)}$ and $C^\dagger(W_{(2,)}) \subseteq W_{(3,)}^{(L)}$ — and acts **nontrivially on both sectors** ($C^\dagger|_{W_{()}} \neq 0$ and $C^\dagger|_{W_{(2,)}} \neq 0$). Choose $v_0 \in W_{()}$ and $v_1 \in W_{(2,)}$ with $C^\dagger v_0 \neq 0$ and $C^\dagger v_1 \neq 0$. Then $(H_L C^\dagger - C^\dagger H_{L-1}) v_a = \Delta E(L, 1, \mu_a)\, C^\dagger v_a$ ($a = 0, 1$), whereas
   $$
   \Delta E(L, k=1, \mu=(2,)) - \Delta E(L, k=1, \mu=()) = \pi^2 (L - 3)\!\left(\frac{2}{(L-1)^2} - \frac{3}{L^2}\right) = -\frac{\pi^2}{L} + \mathcal{O}(L^{-2}) \neq 0
   $$
   for every integer $L \ge 4$ (since $2L^2 = 3(L-1)^2 \iff L = 3 + \sqrt{6} \notin \mathbb{Z}$). Hence **no** scalar $\varepsilon_1 \in \mathbb{C}$ satisfies $(H_L C^\dagger - C^\dagger H_{L-1})|_{W_\mu} = \varepsilon_1 C^\dagger|_{W_\mu}$ on both $\mu = ()$ and $\mu = (2,)$ (and in particular no such $C^\dagger$ satisfies $H_L C^\dagger - C^\dagger H_{L-1} = \varepsilon_1 C^\dagger$ on $\mathcal{H}_{L-1}$). *(By contrast, a rank-one map $|\psi'\rangle\langle\psi|$ between single eigenstates of $H_{L-1}$ and $H_L$ trivially satisfies $H_L C^\dagger - C^\dagger H_{L-1} = (E' - E)C^\dagger$; the obstruction applies specifically to maps sending both $W_{()}$ and $W_{(2,)}$ nontrivially into their insertion-rule image sectors $W_{()}^{(L)}$ and $W_{(3,)}^{(L)}$.)*
4. **Gauge-freedom collapse and real-space non-locality.** Spin covariance alone leaves a unitary freedom of real dimension $\sum_\mu \sum_J m_{\mu,J}^2$ (growing far faster than the number of motifs), which Yangian intertwining collapses to $\mathbb{C}^{\#\mu}$ and polar normalization collapses to $U(1)^{\#\mu}$. We also quantify the exact single-site insertion fraction of $\|B^\dagger_{1\uparrow}\|_F^2$ and the 0/2/4/6-spinon motif leakage of two-spinon Talstra–Strong insertions $O^\dagger_\downarrow(x_2) O^\dagger_\uparrow(x_1)|\Omega_4\rangle$.

---

## Theorem 5 — Exact Talstra–Strong (`cond-mat/9704001`) Audit Across $N = 2\text{–}16$

Directly verified in Python ($N = 2\text{–}10$) and zero-dependency ISO C++17 (direct Gram–Schmidt $N = 2\text{–}16$, sector-restricted up to $\binom{17}{8} = 24{,}310$, plus exact translation-symmetry momentum-resolved decomposition across $N = 2\text{–}20$, cross-checked against brute-force Gram–Schmidt to `9.77e-15`):
1. $\|\Psi^{(0)}_N\|^2 = \frac{N!}{M!} N^M 2^{-M(N-1)}$ matches TS97 Eq. (7) $C^{(0)}$ exactly (`max |log ratio| = 4.26e-14` across $N = 2\text{–}20$).
2. $\|\Psi^{(1)}_{N+1}(x)\|^2 = M! (N+1)^M 2^{-M(N-1)}$, whereas TS97 Eq. (7) printed $C^{(1)} = M! N^M 2^{-M(N-1)}$ — omitting a factor $\big(\frac{N+1}{N}\big)^{N/2} \to \sqrt{e} = 1.64872127\ldots$ (an $\mathcal{O}(1)$ $64.9\%$ normalization error surviving as $N \to \infty$).
3. The exact localized 1-spinon overlap kernel is $\langle \Psi^{(1)}_{N+1}(i)|\Psi^{(1)}_{N+1}(j)\rangle / \|\Psi^{(1)}_{N+1}\|^2 = P_M\!\big(\cos\frac{\pi(i-j)}{N+1}\big)$, whereas TS97 Eq. (8) printed denominator $N$ instead of $N+1$.
4. **Momentum-resolved Eq. (6) vs localized state (corrected in round-1 revision; `AUD-03` withdrawn as a discrepancy).** TS97's sentence *"at least 99.4% of the weight of the spin insertion seems to lie on the single spinon"* (p. 3, left column) immediately follows their momentum-resolved spectral function $A_s(k, \omega)$ in Eq. (6). Across $N = 4\text{–}20$, every in-band momentum mode of $O^\dagger(k)|\Psi^{(0)}_N\rangle$ carries one-spinon weight $W_1(k) \in [99.4159\%,\,100.0000\%]$ (minimum `0.9941585643` $= 99.416\%$ at $N = 16$, $n = 4$; `0.9941763302` at $N = 18$; `0.9942288171` at $N = 20$), which **agrees** with TS97's statement. By contrast, the **localized** insertion state $O^\dagger_\uparrow(x)|\Psi^{(0)}_N\rangle$ is a distinct quantity: it superposes all $N+1$ momentum modes, including the $M$ out-of-band modes (zero 1-spinon overlap, carrying `2.091%` of the norm at $N = 16$ and `2.119%` at $N = 20$), which lowers $W_1^{\mathrm{loc}}(N)$ from `0.985410` ($N = 4$) to `0.975249` ($97.525\%$ at $N = 16$) and `0.974786` ($97.479\%$ at $N = 20$).
5. The single-state localized overlap matches TS97's printed $0.984 + \mathcal{O}(N^{-3/2})$ (`0.986331` at $N = 8$, `0.984524` at $N = 16$, `0.984241` at $N = 20$; visual PDF inspection confirms the printed exponent is $-3/2$, not $-2$).

---

## Theorem 6 — Dynamic Primary-Source Audit

`scripts/audit_literature.py` performs 10 programmatic calculation checks (zero hardcoded `verified`/`confirmed` booleans) across Talstra & Strong (`cond-mat/9704001v2`), Jiang–Lamers–Miao (*SciPost Phys.* 21, 123 (2026), `arXiv:2606.20168`), Greiter & Schuricht (`arXiv:0705.1467`), and Physics Commons `#6091` (Kuang 2026), plus 6 `manual_reading_only` background records (`cond-mat/9401001v3`, `arXiv:0711.1531v2`, `arXiv:2407.08727v2`, `arXiv:2609.03018v1`, `arXiv:2308.16865`, and `#3576`). Three entries are dynamically flagged (`AUD-01`, `AUD-02` for the two printed-equation typos in `cond-mat/9704001v2`, and `AUD-08` for the JLM equation-numbering update `(3.10) -> (39)`); `AUD-03` is unflagged after evaluating the Eq. (6) in-band momentum modes across $N = 4\text{–}20$. Exact numeric outputs and flags are recorded in `data/audit_report.json`.
