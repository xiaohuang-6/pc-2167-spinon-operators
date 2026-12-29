"""Shared exact Haldane-Shastry, Yangian, polar intertwiner, polar field,
and fused R-matrix primitives for PC-2167.

Conventions match:
- PC-2167 problem statement: H_L = J (pi/L)^2 sum_{x<y} S_x . S_y / sin^2[pi(x-y)/L],
  with J = 1, hbar = 1, lattice spacing 1, sites 1..L (0-indexed 0..L-1).
- Bit convention: bit x == 0 is spin up (S^z = +1/2), bit x == 1 is spin down (S^z = -1/2).
- Motif mu: strictly increasing tuple of pair starts m in {1..L-1} with m_{a+1} >= m_a + 2.
  Run lengths s = (s_0, ..., s_M) with M = |mu|, L = 2M + sum(s).
  Run centers c_j = 2j + sum_{a<j} s_a + s_j/2 - L/2.
- Auxiliary space W_mu = bigotimes_{j: s_j > 0} Sym^{s_j}(C^2), ordered by increasing j,
  with occupation basis |n_{j,down}> for n_{j,down} = 0..s_j (so m_j = s_j/2 - n_{j,down}).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import flint


def motifs_for_length(L: int) -> List[Tuple[int, ...]]:
    """Return all Haldane-Shastry motifs (increasing tuples of 1-based dimer starts) for length L."""
    if L == 0:
        return [()]
    res: List[Tuple[int, ...]] = []

    def rec(pos: int, cur: List[int]) -> None:
        if pos > L:
            res.append(tuple(cur))
            return
        # single slot at pos
        rec(pos + 1, cur)
        # dimer at (pos, pos+1)
        if pos + 1 <= L:
            cur.append(pos)
            rec(pos + 2, cur)
            cur.pop()

    rec(1, [])
    return sorted(res, key=lambda mu: (len(mu), mu))


def motif_runs(L: int, mu: Tuple[int, ...]) -> Tuple[List[int], List[float], List[Tuple[int, int]]]:
    """Return (run_lengths s_0..s_M, run_centers c_0..c_M, slot_ranges [(a_j, b_j)]).

    slot_ranges gives inclusive 1-based single-slot ranges; empty runs have a_j = pos, b_j = pos - 1.
    """
    M = len(mu)
    s: List[int] = []
    ranges: List[Tuple[int, int]] = []
    pos = 1
    for m in mu:
        length = m - pos
        s.append(length)
        ranges.append((pos, m - 1))
        pos = m + 2
    length = L + 1 - pos
    s.append(length)
    ranges.append((pos, L))
    assert 2 * M + sum(s) == L
    c = [2 * j + sum(s[:j]) + s[j] / 2.0 - L / 2.0 for j in range(M + 1)]
    return s, c, ranges


def motif_energy(L: int, mu: Tuple[int, ...], J: float = 1.0) -> float:
    """Exact energy of motif mu for H_L = J (pi/L)^2 sum_{x<y} S_x.S_y / sin^2[pi(x-y)/L]."""
    if L == 0:
        return 0.0
    g = J * (math.pi ** 2) / (L ** 2)
    e_fm = g * L * (L ** 2 - 1) / 24.0
    return e_fm - g * sum(m * (L - m) for m in mu)


def motif_momentum_angle(L: int, mu: Tuple[int, ...]) -> float:
    """Translation angle (advancing coordinates by +1) modulo 2pi: 2pi sum(m)/L."""
    if L == 0:
        return 0.0
    return (2.0 * math.pi * sum(mu) / L) % (2.0 * math.pi)


def slot_energy_f(L: int, k: int) -> float:
    """F_L(k) = ((k - 1/2)(L - k + 1/2) + 1/4) / 2."""
    x = k - 0.5
    return (x * (L - x) + 0.25) / 2.0


def spin_matrices_float(s: int) -> np.ndarray:
    """Return (3, s+1, s+1) spin-s/2 Hermitian generators [Sx, Sy, Sz] in |m=s/2-t> basis."""
    d = s + 1
    m = np.array([0.5 * s - t for t in range(d)], dtype=np.float64)
    Sz = np.diag(m).astype(np.complex128)
    Sp = np.zeros((d, d), dtype=np.complex128)
    for t in range(d - 1):
        # <t | S^+ | t+1> with m_{t+1} = s/2 - t - 1
        Sp[t, t + 1] = math.sqrt((s - t) * (t + 1))
    Sm = Sp.conj().T
    Sx = 0.5 * (Sp + Sm)
    Sy = -0.5j * (Sp - Sm)
    return np.stack([Sx, Sy, Sz], axis=0)


def cross_vec(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.stack([
        A[1] @ B[2] - A[2] @ B[1],
        A[2] @ B[0] - A[0] @ B[2],
        A[0] @ B[1] - A[1] @ B[0],
    ], axis=0)


def kron_list(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for m in mats:
        out = np.kron(out, m)
    return out


def lattice_spin_ops(L: int) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Return (per-site S_i [3, 2^L, 2^L], total S [3, 2^L, 2^L], rapidity K [3, 2^L, 2^L]).

    Uses bit convention: bit i == 0 is spin up (index 0), bit i == 1 is spin down (index 1).
    To keep kron ordering consistent with bit-index i (LSB = site 0):
    site i acts on tensor factor (L - 1 - i) in standard big-endian kron, OR we construct directly by bit ops!
    We construct directly using bit masks so basis index b = sum_{i=0}^{L-1} bit_i * 2^i.
    """
    dim = 1 << L
    sites: List[np.ndarray] = []
    idx = np.arange(dim, dtype=np.int64)
    for i in range(L):
        mask = 1 << i
        bit = (idx >> i) & 1
        Sz = np.diag(np.where(bit == 0, 0.5, -0.5)).astype(np.complex128)
        Sx = np.zeros((dim, dim), dtype=np.complex128)
        Sy = np.zeros((dim, dim), dtype=np.complex128)
        flipped = idx ^ mask
        Sx[flipped, idx] = 0.5
        # <up | Sy | down> = -i/2, <down | Sy | up> = +i/2
        Sy[flipped, idx] = np.where(bit == 0, 0.5j, -0.5j)
        sites.append(np.stack([Sx, Sy, Sz], axis=0))
    S = sum(sites) if L > 0 else np.zeros((3, 1, 1), dtype=np.complex128)
    K = np.zeros((3, dim, dim), dtype=np.complex128)
    for i in range(L):
        for j in range(i + 1, L):
            # K = sum_{i<j} cot[pi*(j - i)/L] S_i x S_j matches Jack motif mu (z_a = exp(+2pi i a/L))
            # and c_j = mean(n - (L+1)/2) with zero reflection!
            c = 1.0 / math.tan(math.pi * (j - i) / L)
            K += c * cross_vec(sites[i], sites[j])
    return sites, S, K


def lattice_hamiltonian(L: int, J: float = 1.0) -> np.ndarray:
    """Exact HS Hamiltonian H_L = J (pi/L)^2 sum_{x<y} S_x . S_y / sin^2[pi(x-y)/L]."""
    dim = 1 << L
    if L == 0:
        return np.zeros((1, 1), dtype=np.complex128)
    H = np.zeros((dim, dim), dtype=np.float64)
    g = J * (math.pi ** 2) / (L ** 2)
    idx = np.arange(dim, dtype=np.int64)
    for x in range(L):
        bx = (idx >> x) & 1
        for y in range(x + 1, L):
            by = (idx >> y) & 1
            s = math.sin(math.pi * (x - y) / L)
            Jxy = g / (s * s)
            same = (bx == by)
            H[idx, idx] += np.where(same, 0.25 * Jxy, -0.25 * Jxy)
            diff_idx = idx[~same]
            flipped = diff_idx ^ (1 << x) ^ (1 << y)
            H[flipped, diff_idx] += 0.5 * Jxy
    return H.astype(np.complex128)


def lattice_translation(L: int) -> np.ndarray:
    """Unitary translation operator advancing site coordinates by +1: (T psi)(sigma_1..sigma_L) = psi(sigma_2..sigma_L, sigma_1).

    Under this convention, T |b_0, b_1, ..., b_{L-1}> = |b_{L-1}, b_0, ..., b_{L-2}>
    i.e. site 0 moves to site 1, ..., site L-1 moves to site 0: wait, check sign!
    If (T psi)(x) = psi(x+1), then <sigma | T | b> = <T^{-1} sigma | b>, so T moves spin at site x+1 to site x.
    We verify the exact sign directly against exp(i * 2pi * sum(m) / L).
    """
    dim = 1 << L
    if L == 0:
        return np.ones((1, 1), dtype=np.complex128)
    T = np.zeros((dim, dim), dtype=np.complex128)
    for b in range(dim):
        # Rotate right by 1 bit: spin at x+1 goes to x
        nb = (b >> 1) | ((b & 1) << (L - 1))
        T[nb, b] = 1.0
    return T


def aux_generators(L: int, mu: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[int], List[float]]:
    """Return (T, Ap, Am, Ts, nonempty_s, nonempty_c) on W_mu = bigotimes_{s_j>0} Sym^{s_j}(C^2)."""
    s_all, c_all, _ = motif_runs(L, mu)
    active = [(sj, cj) for sj, cj in zip(s_all, c_all) if sj > 0]
    if not active:
        z = np.zeros((3, 1, 1), dtype=np.complex128)
        return z, z, z, [], [], []
    ns = [a[0] for a in active]
    nc = [a[1] for a in active]
    dims = [x + 1 for x in ns]
    K = len(ns)
    Ts: List[np.ndarray] = []
    for a in range(K):
        sa = spin_matrices_float(ns[a])
        comps = []
        for comp in range(3):
            ops = [np.eye(dims[b], dtype=np.complex128) for b in range(K)]
            ops[a] = sa[comp]
            comps.append(kron_list(ops))
        Ts.append(np.stack(comps, axis=0))
    T = sum(Ts)
    Ap = sum(nc[a] * Ts[a] for a in range(K))
    Am = sum(nc[a] * Ts[a] for a in range(K))
    for a in range(K):
        for b in range(a + 1, K):
            cr = cross_vec(Ts[a], Ts[b])
            Ap = Ap + 1j * cr
            Am = Am - 1j * cr
    return T, Ap, Am, Ts, ns, nc


def _expand_from_hw(v_hw: np.ndarray, S: np.ndarray, K: np.ndarray, T: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Build F : W_mu -> H_L from its highest-weight vector v_hw = F |0> using cyclic lowering words.

    Uses exact linear-system least-squares? No: directly builds basis of W_mu by applying
    T^- = T^x - i T^y, T^+ = T^x + i T^y, A^z in BFS order, mirroring with S^-, S^+, K^z!
    Since W_mu is irreducible over (T, A), BFS reaches the entire space W_mu.
    """
    dim_phys = v_hw.shape[0]
    dim_aux = T.shape[2]
    if dim_aux == 1:
        return v_hw.reshape(dim_phys, 1)

    aux_ops = [T[0] - 1j * T[1], T[0] + 1j * T[1], A[2]]
    phys_ops = [S[0] - 1j * S[1], S[0] + 1j * S[1], K[2]]

    w0 = np.zeros(dim_aux, dtype=np.complex128)
    w0[0] = 1.0
    W_cols = [w0]
    V_cols = [v_hw.copy()]
    # Orthogonalized basis for checking independence in W_mu
    Q_cols = [w0 / np.linalg.norm(w0)]

    head = 0
    while head < len(W_cols) and len(W_cols) < dim_aux:
        w = W_cols[head]
        v = V_cols[head]
        head += 1
        for oa, op in zip(aux_ops, phys_ops):
            nw = oa @ w
            nv = op @ v
            # Check independence of nw from Q_cols
            res = nw.copy()
            for q in Q_cols:
                res -= np.vdot(q, res) * q
            rn = float(np.linalg.norm(res))
            if rn > 1e-10:
                Q_cols.append(res / rn)
                W_cols.append(nw)
                V_cols.append(nv)
                if len(W_cols) == dim_aux:
                    break
    assert len(W_cols) == dim_aux, f"BFS spanned only {len(W_cols)}/{dim_aux}"
    W = np.column_stack(W_cols)
    V = np.column_stack(V_cols)
    # F W = V => F = V W^{-1}
    F = V @ np.linalg.inv(W)
    return F


def _jack_hw_vector(L: int, mu: Tuple[int, ...]) -> np.ndarray:
    """Exact Yangian highest-weight (Jack) state |0>_mu on the HS lattice, normalized with
    first nonzero spin-string entry positive real (matching #6091 Eq. (1) phase convention).

    Here nu_i = mu_{M-i+1} - 2(M-i) - 1, and coefficient at down-sites 1 <= a_1 < ... < a_M <= L
    is (prod z_i) prod_{i<j}(z_i - z_j)^2 P^{(1/2)}_nu(z), z_k = exp(2pi i a_k / L).
    """
    dim = 1 << L
    M = len(mu)
    if M == 0:
        v = np.zeros(dim, dtype=np.complex128)
        v[0] = 1.0  # all-up state (bit string 0)
        return v

    # Compute monic Jack polynomial P^(1/2)_nu in M variables via exact triangular eigenproblem
    # of D_jack = sum_i D_i^2 + 2 sum_{i<j} (z_i+z_j)/(z_i-z_j) (D_i - D_j).
    # Equivalently, we use the exact Laplace-Beltrami matrix in the monomial symmetric basis m_lambda!
    nu = tuple(mu[M - i - 1] - 2 * (M - i - 1) - 1 for i in range(M))
    assert all(nu[i] >= nu[i + 1] for i in range(M - 1)) and nu[-1] >= 0

    # Generate all partitions lambda of |nu| with <= M parts dominated by nu
    total = sum(nu)
    parts: List[Tuple[int, ...]] = []

    def gen_parts(rem: int, max_val: int, cur: List[int]) -> None:
        if len(cur) == M:
            if rem == 0:
                t = tuple(cur)
                # Check dominance: sum_{<=k} t_i <= sum_{<=k} nu_i
                s1 = s2 = 0
                ok = True
                for i in range(M):
                    s1 += t[i]
                    s2 += nu[i]
                    if s1 > s2:
                        ok = False
                        break
                if ok:
                    parts.append(t)
            return
        if rem == 0:
            t = tuple(cur + [0] * (M - len(cur)))
            s1 = s2 = 0
            ok = True
            for i in range(M):
                s1 += t[i]
                s2 += nu[i]
                if s1 > s2:
                    ok = False
                    break
            if ok:
                parts.append(t)
            return
        lo = 0
        hi = min(max_val, rem)
        for v in range(hi, lo - 1, -1):
            # quick prune
            if v * (M - len(cur)) < rem:
                break
            cur.append(v)
            gen_parts(rem - v, v, cur)
            cur.pop()

    gen_parts(total, nu[0], [])
    # Sort descending so nu is index 0
    parts.sort(reverse=True)
    assert parts[0] == nu
    part_idx = {p: i for i, p in enumerate(parts)}
    np_ = len(parts)

    # Action of D_jack on monomial symmetric polynomial m_lambda (alpha = 1/2, beta = 2):
    # Diagonal: e(lambda) = sum_i lambda_i^2 + 2 sum_{i<j} (lambda_i - lambda_j)
    # Wait: beta = 2 => (z_i+z_j)/(z_i-z_j) (D_i - D_j) gives raising terms:
    # For a>b with lam_a > lam_b: (z_a+z_b)/(z_a-z_b) (z_a^{lam_a} z_b^{lam_b} - z_a^{lam_b} z_b^{lam_a})
    # = (lam_a - lam_b) [ z_a^{lam_a} z_b^{lam_b} + z_a^{lam_b} z_b^{lam_a} + 2 sum_{r=1}^{lam_a-lam_b-1} z_a^{lam_a-r} z_b^{lam_b+r} ].
    # Therefore coefficient of m_mu in D_jack m_lambda is exact!
    # Wait: compute action on the leading monomial z^lambda, symmetrize into m_mu!
    from itertools import permutations

    def distinct_perms(tup: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        return sorted(set(permutations(tup)))

    # Normalize using the leading monomial coefficient of m_mu (i.e. count occurrences of mu)
    mat = np.zeros((np_, np_), dtype=np.float64)
    for col, lam in enumerate(parts):
        # Diagonal term
        diag = sum(x * x for x in lam) + 2 * sum(lam[i] - lam[j] for i in range(M) for j in range(i + 1, M))
        mat[col, col] = diag
        # Off-diagonal: apply 2 sum_{a<b} (z_a+z_b)/(z_a-z_b)(D_a - D_b) to m_lam,
        # accumulate coefficient of each sorted partition mu != lam.
        # Since m_lam = sum_{p in distinct_perms(lam)} z^p, apply operator to each z^p and collect
        # ONLY sorted (weakly decreasing) exponents mu (their coeff equals coeff of m_mu!).
        for p in distinct_perms(lam):
            for a in range(M):
                for b in range(a + 1, M):
                    pa, pb = p[a], p[b]
                    # Only pa > pb: pairs (z_a^{pa} z_b^{pb} + z_a^{pb} z_b^{pa}) once per unordered pair!
                    if pa > pb:
                        diff = pa - pb
                        for r in range(1, diff):
                            np_tup = list(p)
                            np_tup[a] = pa - r
                            np_tup[b] = pb + r
                            if all(np_tup[i] >= np_tup[i + 1] for i in range(M - 1)):
                                tp = tuple(np_tup)
                                if tp in part_idx and tp != lam:
                                    mat[part_idx[tp], col] += 4.0 * diff

    # Triangular solve (mat - e(nu) I) c = 0 with c[0] = 1
    e_nu = mat[0, 0]
    coeffs = np.zeros(np_, dtype=np.float64)
    coeffs[0] = 1.0
    for row in range(1, np_):
        denom = e_nu - mat[row, row]
        assert abs(denom) > 1e-12, f"Degenerate Jack eigenvalue at {parts[row]} vs {nu}"
        rhs = sum(mat[row, col] * coeffs[col] for col in range(row))
        coeffs[row] = rhs / denom

    # Evaluate on all M-subsets of {1..L}
    from itertools import combinations
    roots = [np.exp(2j * math.pi * a / L) for a in range(1, L + 1)]
    # Precompute monomials for each partition
    part_perms = [distinct_perms(p) for p in parts]
    v = np.zeros(dim, dtype=np.complex128)
    for combo in combinations(range(L), M):
        zs = [roots[i] for i in combo]
        prod_z = 1.0 + 0.0j
        for z in zs:
            prod_z *= z
        vand2 = 1.0 + 0.0j
        for i in range(M):
            for j in range(i + 1, M):
                d = zs[i] - zs[j]
                vand2 *= d * d
        pval = 0.0 + 0.0j
        for c_i, plist in zip(coeffs, part_perms):
            if abs(c_i) == 0.0:
                continue
            msum = 0.0 + 0.0j
            for p in plist:
                term = 1.0 + 0.0j
                for z, e in zip(zs, p):
                    if e:
                        term *= z ** e
                msum += term
            pval += c_i * msum
        bit_idx = 0
        for i in combo:
            bit_idx |= (1 << i)
        v[bit_idx] = prod_z * vand2 * pval

    norm = float(np.linalg.norm(v))
    assert norm > 1e-14, f"Zero Jack state for L={L}, mu={mu}"
    v /= norm
    # Fix phase: first nonzero entry (in increasing bit-index order) is positive real
    for val in v:
        if abs(val) > 1e-12:
            phase = val / abs(val)
            v /= phase
            break
    return v


def build_polar_intertwiner(
    L: int,
    mu: Tuple[int, ...],
    S: np.ndarray | None = None,
    K: np.ndarray | None = None,
    sign: str = "+",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (F, G, U) for motif mu on length L, where:
      S F = F T,   K F = F A_sign,
      F |all-up> = |0>_mu (unit norm, first nonzero spin-string entry > 0),
      G = F^dagger F,   U = F G^{-1/2}.
    """
    if L == 0:
        one = np.ones((1, 1), dtype=np.complex128)
        return one, one, one
    if S is None or K is None:
        _, S, K = lattice_spin_ops(L)
    T, Ap, Am, _, _, _ = aux_generators(L, mu)
    A = Ap if sign == "+" else Am
    v_hw = _jack_hw_vector(L, mu)
    F = _expand_from_hw(v_hw, S, K, T, A)
    G = F.conj().T @ F
    G = 0.5 * (G + G.conj().T)
    evals, evecs = np.linalg.eigh(G)
    assert evals[0] > 1e-12, f"Non-positive G for L={L}, mu={mu}: min ev={evals[0]}"
    G_inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.conj().T
    U = F @ G_inv_sqrt
    return F, G, U


def build_all_polar_isometries(L: int) -> Tuple[Dict[Tuple[int, ...], np.ndarray], Dict[Tuple[int, ...], np.ndarray], Dict[Tuple[int, ...], np.ndarray]]:
    """Return dicts (F_dict, G_dict, U_dict) keyed by motif mu for chain length L."""
    if L == 0:
        one = np.ones((1, 1), dtype=np.complex128)
        return {(): one}, {(): one}, {(): one}
    _, S, K = lattice_spin_ops(L)
    Fs, Gs, Us = {}, {}, {}
    for mu in motifs_for_length(L):
        F, G, U = build_polar_intertwiner(L, mu, S=S, K=K, sign="+")
        Fs[mu] = F
        Gs[mu] = G
        Us[mu] = U
    return Fs, Gs, Us


def _aux_index_maps(s_list: List[int]) -> Tuple[List[int], List[int]]:
    """Return active run indices and dims [s_j + 1] for nonempty runs."""
    active_j = [j for j, sj in enumerate(s_list) if sj > 0]
    dims = [s_list[j] + 1 for j in active_j]
    return active_j, dims


def _coords_to_idx(coords: Sequence[int], dims: Sequence[int]) -> int:
    idx = 0
    for c, d in zip(coords, dims):
        idx = idx * d + c
    return idx


def _idx_to_coords(idx: int, dims: Sequence[int]) -> List[int]:
    coords = [0] * len(dims)
    for i in range(len(dims) - 1, -1, -1):
        idx, coords[i] = divmod(idx, dims[i])
    return coords


def build_run_insertion_matrix(L_in: int, mu_in: Tuple[int, ...], k: int, sigma: int) -> Tuple[Tuple[int, ...] | None, np.ndarray | None, int | None]:
    """Build the auxiliary symmetrizing insertion matrix iota : W_{mu_in} -> W_{mu_out}
    for inserting a single of spin sigma (0=up, 1=down) at output slot k in 1..(L_in+1).

    Returns (mu_out, iota, run_j) or (None, None, None) if gap splits a dimer.
    """
    L_out = L_in + 1
    # Gap in old interval is after slot k - 1 (so between k-1 and k).
    # Forbidden iff some dimer starts at m == k - 1.
    if (k - 1) in mu_in:
        return None, None, None
    # New motif: dimers starting >= k shift right by +1
    mu_out = tuple(m + 1 if m >= k else m for m in mu_in)
    # Which run j contains this gap? Number of dimers starting < k-1 (i.e. < k since k-1 not in mu_in)
    run_j = sum(1 for m in mu_in if m < k)

    s_in, _, _ = motif_runs(L_in, mu_in)
    s_out, _, _ = motif_runs(L_out, mu_out)
    assert s_out[run_j] == s_in[run_j] + 1

    act_in, dims_in = _aux_index_maps(s_in)
    act_out, dims_out = _aux_index_maps(s_out)
    d_in = int(np.prod(dims_in)) if dims_in else 1
    d_out = int(np.prod(dims_out)) if dims_out else 1
    iota = np.zeros((d_out, d_in), dtype=np.complex128)

    sj = s_in[run_j]
    # Position of run_j in active lists
    out_pos = act_out.index(run_j)
    in_pos = act_in.index(run_j) if sj > 0 else None

    for idx_in in range(d_in):
        c_in = _idx_to_coords(idx_in, dims_in) if dims_in else []
        if sj == 0:
            n_down = 0
            c_out = []
            # Insert coordinate sigma at out_pos
            it = iter(c_in)
            for p in range(len(act_out)):
                if p == out_pos:
                    c_out.append(sigma)
                else:
                    c_out.append(next(it))
            amp = 1.0
        else:
            n_down = c_in[in_pos]
            n_up = sj - n_down
            amp = math.sqrt(((n_up + 1) if sigma == 0 else (n_down + 1)) / (sj + 1))
            c_out = list(c_in)
            c_out[out_pos] = n_down + sigma
        idx_out = _coords_to_idx(c_out, dims_out)
        iota[idx_out, idx_in] = amp
    return mu_out, iota, run_j


def build_polar_field_operators(
    L: int,
    U_prev: Dict[Tuple[int, ...], np.ndarray],
    U_curr: Dict[Tuple[int, ...], np.ndarray],
) -> Dict[Tuple[int, int], np.ndarray]:
    """Build full dense polar-normalized spinon creation matrices B^dagger_{k, sigma} : H_{L-1} -> H_L
    for k = 1..L and sigma in {0 (up), 1 (down)}.
    """
    L_in = L - 1
    dim_in = 1 << L_in
    dim_out = 1 << L
    ops: Dict[Tuple[int, int], np.ndarray] = {}
    for k in range(1, L + 1):
        for sigma in (0, 1):
            Bdag = np.zeros((dim_out, dim_in), dtype=np.complex128)
            for mu_in, U_in in U_prev.items():
                mu_out, iota, _ = build_run_insertion_matrix(L_in, mu_in, k, sigma)
                if mu_out is None:
                    continue
                U_out = U_curr[mu_out]
                Bdag += U_out @ iota @ U_in.conj().T
            ops[(k, sigma)] = Bdag
    return ops


def fused_R_matrix(sa: int, sb: int, u: float) -> np.ndarray:
    """Fused rational Yang R-matrix R^{(sa, sb)}(u) on Sym^{sa}(C^2) x Sym^{sb}(C^2)
    normalized to +1 on highest spin J = (sa+sb)/2, with eigenvalue
        lambda_J(u) = prod_{k=J+1}^{p+q} (u - k)/(u + k),  p=sa/2, q=sb/2.
    """
    p, q = 0.5 * sa, 0.5 * sb
    Sa = [np.kron(spin_matrices_float(sa)[c], np.eye(sb + 1, dtype=np.complex128)) for c in range(3)]
    Sb = [np.kron(np.eye(sa + 1, dtype=np.complex128), spin_matrices_float(sb)[c]) for c in range(3)]
    S2 = sum((Sa[c] + Sb[c]) @ (Sa[c] + Sb[c]) for c in range(3))
    evals, evecs = np.linalg.eigh(0.5 * (S2 + S2.conj().T))
    R = np.zeros_like(S2)
    for i, ev in enumerate(evals):
        J = 0.5 * round(-1.0 + math.sqrt(max(0.0, 1.0 + 4.0 * float(ev.real))))
        lam = 1.0
        k = J + 1.0
        while k <= p + q + 1e-9:
            lam *= (u - k) / (u + k)
            k += 1.0
        v = evecs[:, i:i + 1]
        R += lam * (v @ v.conj().T)
    return R


def embed_pair_op(R: np.ndarray, a: int, b: int, dims: Sequence[int]) -> np.ndarray:
    """Embed two-body operator R acting on factors (a, b) (a < b) into tensor product of dims."""
    K = len(dims)
    D = int(np.prod(dims))
    strides = [1] * K
    for i in range(K - 2, -1, -1):
        strides[i] = strides[i + 1] * dims[i + 1]
    R4 = R.reshape(dims[a], dims[b], dims[a], dims[b])
    out = np.zeros((D, D), dtype=np.complex128)
    for idx in range(D):
        coords = _idx_to_coords(idx, dims)
        ca, cb = coords[a], coords[b]
        for na in range(dims[a]):
            for nb in range(dims[b]):
                val = R4[na, nb, ca, cb]
                if val != 0.0:
                    nc = list(coords)
                    nc[a], nc[b] = na, nb
                    out[_coords_to_idx(nc, dims), idx] += val
    return out


def yang_baxter_reversal_metric(L: int, mu: Tuple[int, ...]) -> np.ndarray:
    """Compute exact fused Yangian R-matrix reversal product R_rev({c_a, s_a}) on W_mu.

    Uses standard reduced word for w_0:
      for a in 0..K-1: for b in a+1..K-1: multiply R_{a,b}(c_b - c_a)
    (order-independent by the Yang-Baxter equation!).
    """
    s_all, c_all, _ = motif_runs(L, mu)
    active = [(sj, cj) for sj, cj in zip(s_all, c_all) if sj > 0]
    if len(active) <= 1:
        d = active[0][0] + 1 if active else 1
        return np.eye(d, dtype=np.complex128)
    ns = [a[0] for a in active]
    nc = [a[1] for a in active]
    dims = [x + 1 for x in ns]
    K = len(ns)
    D = int(np.prod(dims))
    # Order: (0,1)(0,2)...(0,K-1)(1,2)...(K-2,K-1) — reduced word for w_0
    # Wait: check exact order for K=4! In the standard bubble-sort word on spectral parameters
    # initially ordered (0,1,2,...,K-1): always swap two adjacent positions carrying original labels (a,b) with a<b!
    perm = list(range(K))
    M = np.eye(D, dtype=np.complex128)
    # Bubble sort to reverse perm to [K-1, ..., 1, 0]
    for _ in range(K):
        for pos in range(K - 1):
            a, b = perm[pos], perm[pos + 1]
            if a < b:
                lo, hi = a, b
                Rab = embed_pair_op(fused_R_matrix(ns[lo], ns[hi], nc[hi] - nc[lo]), lo, hi, dims)
                M = Rab @ M
                perm[pos], perm[pos + 1] = b, a
    return M


def arb_ctx(dps: int = 80) -> None:
    flint.ctx.dps = dps


def arb_max_err(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.max(np.abs(A - B))) if A.size else 0.0
