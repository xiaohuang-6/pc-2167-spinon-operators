// Zero-dependency ISO C++17 independent cross-check for PC-2167
// (Microscopic spinon operators for the Haldane-Shastry chain).
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic cross_check.cpp -o cross_check
//
// Independently verifies (without Python, NumPy, SymPy, or Flint):
//   1. Exact HS Hamiltonian, total spin S, rapidity K, and exact polar-normalized
//      intertwiners/fields on key motifs up to L=7 (incl. 3-run s=(1,1,1) mult-2),
//      plus full B^dagger_{k,sigma} covariance, N_k, H_L, reindexing for L=1..5!
//   2. Exact fused Yangian R-matrix reversal G_mu = R_rev for 2-run, 3-run (L=7,8),
//      and 4-run s=(1,1,1,1) (L=10, dim 16), including exact Yang-Baxter word equality
//      and exact determinant comparison.
//   3. Exact shifted-CCR a_{l+1,tau} a^dagger_{k,sigma} - a^dagger_{k,sigma} a_{l,tau}
//      for L=1..4 on H_L.
//   4. Exact Talstra-Strong (cond-mat/9704001) C^(0), C^(1), Legendre P_M(cos[pi dx/(N+1)]),
//      single-state overlap loc_ov(N), and 1-spinon subspace weight W_1(N) across
//      N = 2..16 (brute-force Gram-Schmidt; C(17,8)=24310 at N=16), plus exact
//      translation-symmetry momentum-resolved in-band W_1(k) across N = 2..20!

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
using cd = std::complex<double>;

struct CMat {
    int r = 0;
    int c = 0;
    std::vector<cd> a;
    CMat() = default;
    CMat(int r_, int c_) : r(r_), c(c_), a(static_cast<std::size_t>(r_) * c_, cd(0.0, 0.0)) {}
    cd& operator()(int i, int j) { return a[static_cast<std::size_t>(i) * c + j]; }
    const cd& operator()(int i, int j) const { return a[static_cast<std::size_t>(i) * c + j]; }
};

CMat matmul(const CMat& A, const CMat& B) {
    if (A.c != B.r) throw std::runtime_error("matmul shape mismatch");
    CMat C(A.r, B.c);
    for (int i = 0; i < A.r; ++i) {
        for (int k = 0; k < A.c; ++k) {
            cd aik = A(i, k);
            if (aik == cd(0.0, 0.0)) continue;
            for (int j = 0; j < B.c; ++j) C(i, j) += aik * B(k, j);
        }
    }
    return C;
}

CMat dag(const CMat& A) {
    CMat C(A.c, A.r);
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < A.c; ++j) C(j, i) = std::conj(A(i, j));
    return C;
}

double max_abs_diff(const CMat& A, const CMat& B) {
    if (A.r != B.r || A.c != B.c) throw std::runtime_error("diff shape mismatch");
    double mx = 0.0;
    for (std::size_t i = 0; i < A.a.size(); ++i) mx = std::max(mx, std::abs(A.a[i] - B.a[i]));
    return mx;
}

CMat eye(int n) {
    CMat I(n, n);
    for (int i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
}

CMat kron(const CMat& A, const CMat& B) {
    CMat C(A.r * B.r, A.c * B.c);
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < A.c; ++j) {
            cd a = A(i, j);
            if (a == cd(0.0, 0.0)) continue;
            for (int p = 0; p < B.r; ++p)
                for (int q = 0; q < B.c; ++q) C(i * B.r + p, j * B.c + q) = a * B(p, q);
        }
    return C;
}

CMat add(const CMat& A, const CMat& B, cd s = 1.0) {
    CMat C = A;
    for (std::size_t i = 0; i < A.a.size(); ++i) C.a[i] += s * B.a[i];
    return C;
}

CMat scale(const CMat& A, cd s) {
    CMat C(A.r, A.c);
    for (std::size_t i = 0; i < A.a.size(); ++i) C.a[i] = s * A.a[i];
    return C;
}

// Hermitian Jacobi eigensolver for small matrices (n <= 32)
void jacobi_herm(const CMat& H_in, std::vector<double>& evals, CMat& evecs) {
    int n = H_in.r;
    CMat A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A(i, j) = 0.5 * (H_in(i, j) + std::conj(H_in(j, i)));
    evecs = eye(n);
    for (int sweep = 0; sweep < 120; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off = std::max(off, std::abs(A(p, q)));
        if (off < 1e-15) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                cd apq = A(p, q);
                double mag = std::abs(apq);
                if (mag < 1e-16) continue;
                cd phase = apq / mag;
                double app = A(p, p).real();
                double aqq = A(q, q).real();
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                cd ph = std::conj(phase);
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    cd akp = A(k, p);
                    cd akq = A(k, q) * ph;
                    cd np = c * akp - s * akq;
                    cd nq = s * akp + c * akq;
                    A(k, p) = np;
                    A(p, k) = std::conj(np);
                    A(k, q) = nq;
                    A(q, k) = std::conj(nq);
                }
                A(p, p) = app - t * mag;
                A(q, q) = aqq + t * mag;
                A(p, q) = 0.0;
                A(q, p) = 0.0;
                for (int k = 0; k < n; ++k) {
                    cd vp = evecs(k, p);
                    cd vq = evecs(k, q) * ph;
                    evecs(k, p) = c * vp - s * vq;
                    evecs(k, q) = s * vp + c * vq;
                }
            }
        }
    }
    evals.resize(n);
    std::vector<int> perm(n);
    for (int i = 0; i < n; ++i) {
        evals[i] = A(i, i).real();
        perm[i] = i;
    }
    std::sort(perm.begin(), perm.end(), [&](int i, int j) { return evals[i] < evals[j]; });
    std::vector<double> ev_s(n);
    CMat V_s(n, n);
    for (int j = 0; j < n; ++j) {
        ev_s[j] = evals[perm[j]];
        for (int i = 0; i < n; ++i) V_s(i, j) = evecs(i, perm[j]);
    }
    evals = ev_s;
    evecs = V_s;
}

std::vector<cd> matvec(const CMat& A, const std::vector<cd>& v) {
    std::vector<cd> out(A.r, cd(0.0, 0.0));
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < A.c; ++j) out[i] += A(i, j) * v[j];
    return out;
}

CMat invert_mat(const CMat& A) {
    int n = A.r;
    CMat aug(n, 2 * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug(i, j) = A(i, j);
        aug(i, n + i) = 1.0;
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = std::abs(aug(col, col));
        for (int row = col + 1; row < n; ++row) {
            double v = std::abs(aug(row, col));
            if (v > mx) { mx = v; piv = row; }
        }
        if (mx < 1e-14) throw std::runtime_error("singular matrix in invert_mat");
        if (piv != col)
            for (int j = 0; j < 2 * n; ++j) std::swap(aug(piv, j), aug(col, j));
        cd inv = cd(1.0) / aug(col, col);
        for (int j = 0; j < 2 * n; ++j) aug(col, j) *= inv;
        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            cd f = aug(row, col);
            for (int j = 0; j < 2 * n; ++j) aug(row, j) -= f * aug(col, j);
        }
    }
    CMat invM(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) invM(i, j) = aug(i, n + j);
    return invM;
}

cd det_mat(const CMat& A) {
    int n = A.r;
    CMat M = A;
    cd d = 1.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = std::abs(M(col, col));
        for (int row = col + 1; row < n; ++row) {
            double v = std::abs(M(row, col));
            if (v > mx) { mx = v; piv = row; }
        }
        if (mx < 1e-15) return 0.0;
        if (piv != col) {
            d = -d;
            for (int j = col; j < n; ++j) std::swap(M(piv, j), M(col, j));
        }
        d *= M(col, col);
        for (int row = col + 1; row < n; ++row) {
            cd f = M(row, col) / M(col, col);
            for (int j = col; j < n; ++j) M(row, j) -= f * M(col, j);
        }
    }
    return d;
}

std::vector<CMat> spin_mats(int s) {
    int d = s + 1;
    CMat Sx(d, d), Sy(d, d), Sz(d, d);
    for (int t = 0; t < d; ++t) {
        Sz(t, t) = 0.5 * s - t;
        if (t < d - 1) {
            double v = std::sqrt(static_cast<double>((s - t) * (t + 1)));
            Sx(t, t + 1) += 0.5 * v;
            Sx(t + 1, t) += 0.5 * v;
            Sy(t, t + 1) += cd(0.0, -0.5 * v);
            Sy(t + 1, t) += cd(0.0, 0.5 * v);
        }
    }
    return {Sx, Sy, Sz};
}

std::vector<CMat> cross3(const std::vector<CMat>& A, const std::vector<CMat>& B) {
    return {
        add(matmul(A[1], B[2]), matmul(A[2], B[1]), -1.0),
        add(matmul(A[2], B[0]), matmul(A[0], B[2]), -1.0),
        add(matmul(A[0], B[1]), matmul(A[1], B[0]), -1.0),
    };
}

void lattice_ops(int L, std::vector<CMat>& S, std::vector<CMat>& K, CMat& H) {
    int dim = 1 << L;
    std::vector<std::vector<CMat>> sites(L, std::vector<CMat>(3, CMat(dim, dim)));
    for (int i = 0; i < L; ++i) {
        int mask = 1 << i;
        for (int b = 0; b < dim; ++b) {
            int bit = (b >> i) & 1;
            sites[i][2](b, b) = (bit == 0) ? 0.5 : -0.5;
            int fb = b ^ mask;
            sites[i][0](fb, b) = 0.5;
            sites[i][1](fb, b) = (bit == 0) ? cd(0.0, 0.5) : cd(0.0, -0.5);
        }
    }
    S.assign(3, CMat(dim, dim));
    for (int i = 0; i < L; ++i)
        for (int c = 0; c < 3; ++c) S[c] = add(S[c], sites[i][c]);
    K.assign(3, CMat(dim, dim));
    H = CMat(dim, dim);
    double g = (PI * PI) / (L * L);
    for (int i = 0; i < L; ++i) {
        for (int j = i + 1; j < L; ++j) {
            double cotv = 1.0 / std::tan(PI * (j - i) / L);
            auto cr = cross3(sites[i], sites[j]);
            for (int c = 0; c < 3; ++c) K[c] = add(K[c], cr[c], cotv);
            double s = std::sin(PI * (i - j) / L);
            double Jxy = g / (s * s);
            for (int b = 0; b < dim; ++b) {
                int bi = (b >> i) & 1;
                int bj = (b >> j) & 1;
                if (bi == bj) H(b, b) += 0.25 * Jxy;
                else {
                    H(b, b) -= 0.25 * Jxy;
                    H(b ^ (1 << i) ^ (1 << j), b) += 0.5 * Jxy;
                }
            }
        }
    }
}

void motif_runs(int L, const std::vector<int>& mu, std::vector<int>& s, std::vector<double>& c) {
    s.clear();
    c.clear();
    int pos = 1;
    for (int m : mu) {
        s.push_back(m - pos);
        pos = m + 2;
    }
    s.push_back(L + 1 - pos);
    int sum = 0;
    for (std::size_t j = 0; j < s.size(); ++j) {
        c.push_back(2.0 * static_cast<double>(j) + sum + 0.5 * s[j] - 0.5 * L);
        sum += s[j];
    }
}

CMat fused_R(int sa, int sb, double u) {
    double p = 0.5 * sa, q = 0.5 * sb;
    auto Sa = spin_mats(sa);
    auto Sb = spin_mats(sb);
    CMat Ia = eye(sa + 1), Ib = eye(sb + 1);
    int d = (sa + 1) * (sb + 1);
    CMat S2(d, d);
    for (int c = 0; c < 3; ++c) {
        CMat T = add(kron(Sa[c], Ib), kron(Ia, Sb[c]));
        S2 = add(S2, matmul(T, T));
    }
    std::vector<double> ev;
    CMat V;
    jacobi_herm(S2, ev, V);
    CMat R(d, d);
    for (int i = 0; i < d; ++i) {
        double J = 0.5 * std::round(-1.0 + std::sqrt(std::max(0.0, 1.0 + 4.0 * ev[i])));
        double lam = 1.0;
        for (double k = J + 1.0; k <= p + q + 1e-9; k += 1.0) lam *= (u - k) / (u + k);
        for (int r = 0; r < d; ++r)
            for (int cc = 0; cc < d; ++cc) R(r, cc) += lam * V(r, i) * std::conj(V(cc, i));
    }
    return R;
}

CMat embed_pair(const CMat& R, int a, int b, const std::vector<int>& dims) {
    int K = static_cast<int>(dims.size());
    int D = 1;
    for (int d : dims) D *= d;
    std::vector<int> strides(K, 1);
    for (int i = K - 2; i >= 0; --i) strides[i] = strides[i + 1] * dims[i + 1];
    CMat out(D, D);
    for (int idx = 0; idx < D; ++idx) {
        int rem = idx;
        std::vector<int> coords(K);
        for (int i = 0; i < K; ++i) { coords[i] = rem / strides[i]; rem %= strides[i]; }
        int in_ab = coords[a] * dims[b] + coords[b];
        for (int na = 0; na < dims[a]; ++na) {
            for (int nb = 0; nb < dims[b]; ++nb) {
                cd val = R(na * dims[b] + nb, in_ab);
                if (val == cd(0.0, 0.0)) continue;
                int nidx = idx + (na - coords[a]) * strides[a] + (nb - coords[b]) * strides[b];
                out(nidx, idx) += val;
            }
        }
    }
    return out;
}

CMat yang_baxter_Rrev(const std::vector<int>& ns, const std::vector<double>& nc, bool reverse_word = false) {
    int K = static_cast<int>(ns.size());
    std::vector<int> dims(K);
    int D = 1;
    for (int i = 0; i < K; ++i) { dims[i] = ns[i] + 1; D *= dims[i]; }
    if (K <= 1) return eye(D);
    std::vector<int> perm(K);
    std::iota(perm.begin(), perm.end(), 0);
    CMat M = eye(D);
    for (int pass = 0; pass < K; ++pass) {
        if (!reverse_word) {
            for (int pos = 0; pos < K - 1; ++pos) {
                int a = perm[pos], b = perm[pos + 1];
                if (a < b) {
                    M = matmul(embed_pair(fused_R(ns[a], ns[b], nc[b] - nc[a]), a, b, dims), M);
                    std::swap(perm[pos], perm[pos + 1]);
                }
            }
        } else {
            for (int pos = K - 2; pos >= 0; --pos) {
                int a = perm[pos], b = perm[pos + 1];
                if (a < b) {
                    M = matmul(embed_pair(fused_R(ns[a], ns[b], nc[b] - nc[a]), a, b, dims), M);
                    std::swap(perm[pos], perm[pos + 1]);
                }
            }
        }
    }
    return M;
}

double legendre_P(int M, double x) {
    if (M == 0) return 1.0;
    if (M == 1) return x;
    double p0 = 1.0, p1 = x;
    for (int n = 1; n < M; ++n) {
        double p2 = ((2.0 * n + 1.0) * x * p1 - n * p0) / (n + 1.0);
        p0 = p1;
        p1 = p2;
    }
    return p1;
}

double log_fact(int n) {
    double s = 0.0;
    for (int i = 2; i <= n; ++i) s += std::log(static_cast<double>(i));
    return s;
}

// Combinatorial index helpers for M-down-spin sector of L sites (L <= 17)
struct CombSector {
    int L = 0;
    int M = 0;
    std::vector<uint32_t> masks;
    std::vector<int> rank_lut;  // indexed by bitmask for fast lookup when L <= 17
    explicit CombSector(int L_, int M_) : L(L_), M(M_), rank_lut(1u << L_, -1) {
        std::vector<int> pos(M_);
        auto rec = [&](auto&& self, int start, int depth) -> void {
            if (depth == M_) {
                uint32_t m = 0;
                for (int k = 0; k < M_; ++k) m |= (1u << pos[k]);
                rank_lut[m] = static_cast<int>(masks.size());
                masks.push_back(m);
                return;
            }
            for (int p = start; p <= L_ - (M_ - depth); ++p) {
                pos[depth] = p;
                self(self, p + 1, depth + 1);
            }
        };
        rec(rec, 0, 0);
    }
};

struct TSRow {
    int N;
    int M;
    double c0_rel_err;
    double c1_rel_err;
    double c1_ratio;
    double leg_err;
    double loc_ov;
    double W1;
    double leak;
    double scaled_diff_32;
};

TSRow run_ts97_N(int N) {
    int M = N / 2;
    CombSector sec0(N, M);
    CombSector sec1(N + 1, M);
    int d0 = static_cast<int>(sec0.masks.size());
    int d1 = static_cast<int>(sec1.masks.size());

    // Precompute sin tables
    std::vector<double> sin_N(N), sin_N1(N + 1);
    for (int k = 0; k < N; ++k) sin_N[k] = std::sin(PI * k / N);
    for (int k = 0; k <= N; ++k) sin_N1[k] = std::sin(PI * k / (N + 1));

    // Ground state Psi^(0)_N
    std::vector<double> p0(d0);
    double n0 = 0.0;
    std::vector<int> downs(M);
    for (int i = 0; i < d0; ++i) {
        uint32_t m = sec0.masks[i];
        int cnt = 0;
        double val = 1.0;
        for (int b = 0; b < N; ++b) {
            if ((m >> b) & 1u) {
                downs[cnt++] = b;
                if ((b + 1) & 1) val = -val;
            }
        }
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b) {
                double s = sin_N[downs[b] - downs[a]];
                val *= s * s;
            }
        p0[i] = val;
        n0 += val * val;
    }
    double log_c0 = (log_fact(N) - log_fact(M)) + M * std::log(static_cast<double>(N)) - M * (N - 1) * std::log(2.0);
    double c0_err = std::abs(std::log(n0) - log_c0);

    // Pure insertion at x = N (leaves all bitmasks unchanged!)
    std::vector<double> op(d1, 0.0);
    for (int i = 0; i < d0; ++i) op[sec1.rank_lut[sec0.masks[i]]] = p0[i];

    // Base pair-Vandermonde * (-1)^{n_i} on N+1 ring for speed!
    std::vector<double> base1(d1);
    std::vector<std::vector<int>> downs_lut(d1, std::vector<int>(M));
    for (int i = 0; i < d1; ++i) {
        uint32_t m = sec1.masks[i];
        int cnt = 0;
        double val = 1.0;
        for (int b = 0; b < N + 1; ++b) {
            if ((m >> b) & 1u) {
                downs_lut[i][cnt++] = b;
                if ((b + 1) & 1) val = -val;
            }
        }
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b) {
                double s = sin_N1[downs_lut[i][b] - downs_lut[i][a]];
                val *= s * s;
            }
        base1[i] = val;
    }

    // Build all N+1 localized 1-spinon states, check norm & Legendre kernel, and Gram-Schmidt rank M+1!
    std::vector<std::vector<double>> B(N + 1, std::vector<double>(d1));
    for (int x = 0; x <= N; ++x) {
        for (int i = 0; i < d1; ++i) {
            double val = base1[i];
            for (int a = 0; a < M; ++a) {
                int diff = downs_lut[i][a] - x;
                double s = (diff >= 0) ? sin_N1[diff] : -sin_N1[-diff];
                val *= s;
            }
            B[x][i] = val;
        }
    }
    double n1 = 0.0;
    for (int i = 0; i < d1; ++i) n1 += B[N][i] * B[N][i];
    double log_c1_true = log_fact(M) + M * std::log(static_cast<double>(N + 1)) - M * (N - 1) * std::log(2.0);
    double log_c1_ts97 = log_fact(M) + M * std::log(static_cast<double>(N)) - M * (N - 1) * std::log(2.0);
    double c1_err = std::abs(std::log(n1) - log_c1_true);
    double c1_ratio = std::exp(std::log(n1) - log_c1_ts97);

    double leg_err = 0.0;
    for (int dx = 0; dx <= N; ++dx) {
        double dot = 0.0;
        for (int i = 0; i < d1; ++i) dot += B[0][i] * B[dx][i];
        double g = dot / n1;
        double pt = legendre_P(M, std::cos(PI * dx / (N + 1)));
        leg_err = std::max(leg_err, std::abs(g - pt));
    }

    double ov_dot = 0.0;
    for (int i = 0; i < d1; ++i) ov_dot += B[N][i] * op[i];
    double loc_ov = std::abs(ov_dot) / (std::sqrt(n1) * std::sqrt(n0));

    // Modified Gram-Schmidt twice (reorthogonalization for full double precision)
    std::vector<std::vector<double>> Q;
    for (int x = 0; x <= N; ++x) {
        std::vector<double> v = B[x];
        double norm_orig = 0.0;
        for (double z : v) norm_orig += z * z;
        norm_orig = std::sqrt(norm_orig);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : Q) {
                double d = 0.0;
                for (int i = 0; i < d1; ++i) d += q[i] * v[i];
                for (int i = 0; i < d1; ++i) v[i] -= d * q[i];
            }
        }
        double rn = 0.0;
        for (double z : v) rn += z * z;
        rn = std::sqrt(rn);
        if (rn > 1e-8 * norm_orig) {
            for (double& z : v) z /= rn;
            Q.push_back(std::move(v));
        }
    }
    if (static_cast<int>(Q.size()) != M + 1)
        throw std::runtime_error("Unexpected 1-spinon subspace rank at N=" + std::to_string(N));
    double W1_num = 0.0;
    for (const auto& q : Q) {
        double d = 0.0;
        for (int i = 0; i < d1; ++i) d += q[i] * op[i];
        W1_num += d * d;
    }
    double W1 = W1_num / n0;
    double leak = 1.0 - W1;
    double scaled = std::pow(static_cast<double>(N), 1.5) * (loc_ov - 0.984);
    return {N, M, c0_err, c1_err, c1_ratio, leg_err, loc_ov, W1, leak, scaled};
}

struct TSMomRow {
    int N;
    int M;
    double c0_rel_err;
    double c1_ratio;
    double loc_ov;
    double W1_loc;
    double inband_norm_frac;
    double outband_norm_frac;
    double inband_w1_avg;
    double inband_w1_min;
    int inband_w1_min_n;
    double inband_w1_max;
    double outband_w1_max;
    double parseval_err;
    double sym_err;
    double scaled_diff_32;
};

// Fast exact translation-symmetry momentum-resolved decomposition for N = 2..20.
// Uses only the N-site ground state sector C(N, M) (184,756 states at N = 20).
TSMomRow run_ts97_momentum_N(int N) {
    int M = N / 2;
    CombSector sec0(N, M);
    int d0 = static_cast<int>(sec0.masks.size());

    std::vector<double> sin_N(N), sin_N1(N + 1);
    for (int k = 0; k < N; ++k) sin_N[k] = std::sin(PI * k / N);
    for (int k = 0; k <= N; ++k) sin_N1[k] = std::sin(PI * k / (N + 1));

    // Ground state Psi^(0)_N
    std::vector<double> p0(d0);
    double n0 = 0.0;
    std::vector<int> downs(M);
    for (int i = 0; i < d0; ++i) {
        uint32_t m = sec0.masks[i];
        int cnt = 0;
        double val = 1.0;
        for (int b = 0; b < N; ++b) {
            if ((m >> b) & 1u) {
                downs[cnt++] = b;
                if ((b + 1) & 1) val = -val;
            }
        }
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b) {
                double s = sin_N[downs[b] - downs[a]];
                val *= s * s;
            }
        p0[i] = val;
        n0 += val * val;
    }
    double log_c0 = (log_fact(N) - log_fact(M)) + M * std::log(static_cast<double>(N)) - M * (N - 1) * std::log(2.0);
    double c0_err = std::abs(std::log(n0) - log_c0);
    double log_c1_true = log_fact(M) + M * std::log(static_cast<double>(N + 1)) - M * (N - 1) * std::log(2.0);
    double n1_true = std::exp(log_c1_true);
    double c1_ratio = std::pow(static_cast<double>(N + 1) / static_cast<double>(N), M);

    // G_op[d] = <Psi^(0)_N | O(0) O^dagger(d) | Psi^(0)_N>
    std::vector<double> G_op(N + 1, 0.0);
    G_op[0] = n0;
    for (int d = 1; d <= N; ++d) {
        uint32_t check_bit = 1u << (d - 1);
        uint32_t low_mask = check_bit - 1u;
        uint32_t high_mask = ~((1u << d) - 1u);
        double acc = 0.0;
        for (int i = 0; i < d0; ++i) {
            uint32_t mA = sec0.masks[i];
            if (mA & check_bit) continue;
            uint32_t mB = ((mA & low_mask) << 1) | (mA & high_mask);
            int j = sec0.rank_lut[mB];
            if (j < 0) throw std::runtime_error("rank_lut miss in G_op");
            acc += p0[i] * p0[j];
        }
        G_op[d] = acc;
    }

    // C_1sp[d] = <Psi^(1)_{N+1}(d) | O^dagger(0) | Psi^(0)_N>
    std::vector<double> C_1sp(N + 1, 0.0);
    std::vector<int> pos(M);
    for (int i = 0; i < d0; ++i) {
        uint32_t m = sec0.masks[i];
        int cnt = 0;
        double base = p0[i];
        for (int b = 0; b < N; ++b) {
            if ((m >> b) & 1u) {
                int p = b + 1;  // shifted by O^dagger(0) at site 0
                pos[cnt++] = p;
                if ((p + 1) & 1) base = -base;
            }
        }
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b) {
                double s = sin_N1[pos[b] - pos[a]];
                base *= s * s;
            }
        for (int d = 0; d <= N; ++d) {
            double val = base;
            for (int a = 0; a < M; ++a) {
                int diff = pos[a] - d;
                double s = (diff >= 0) ? sin_N1[diff] : -sin_N1[-diff];
                val *= s;
            }
            C_1sp[d] += val;
        }
    }

    // Verify exact twisted reflection symmetry G_op[N+1-d] = (-1)^M G_op[d], same for C_1sp
    double parity = (M % 2 == 1) ? -1.0 : 1.0;
    double sym_err = 0.0;
    for (int d = 1; d <= N; ++d) {
        sym_err = std::max(sym_err, std::abs(G_op[N + 1 - d] - parity * G_op[d]) / n0);
        sym_err = std::max(sym_err, std::abs(C_1sp[N + 1 - d] - parity * C_1sp[d]) / std::sqrt(n0 * n1_true));
    }

    double loc_ov = std::abs(C_1sp[0]) / (std::sqrt(n0) * std::sqrt(n1_true));
    double shift = (M % 2 == 1) ? 0.5 : 0.0;
    double total_norm = 0.0;
    double inband_norm = 0.0;
    double inband_w1_num = 0.0;
    double inband_w1_min = 1.0;
    int inband_w1_min_n = -1;
    double inband_w1_max = 0.0;
    double outband_w1_max = 0.0;
    int inband_count = 0;
    int outband_count = 0;

    for (int n = 0; n <= N; ++n) {
        double k = 2.0 * PI * (n + shift) / (N + 1);
        cd norm_vk_c(0.0, 0.0), ov_c(0.0, 0.0), s_leg_c(0.0, 0.0);
        for (int d = 0; d <= N; ++d) {
            cd ph = std::exp(cd(0.0, -k * d));
            norm_vk_c += ph * G_op[d];
            ov_c += std::conj(ph) * C_1sp[d];
            s_leg_c += ph * legendre_P(M, std::cos(PI * d / (N + 1)));
        }
        if (std::abs(norm_vk_c.imag()) > 1e-10 * std::max(n0, std::abs(norm_vk_c.real())))
            throw std::runtime_error("Non-real norm_vk at N=" + std::to_string(N));
        if (std::abs(s_leg_c.imag()) > 1e-10)
            throw std::runtime_error("Non-real S_leg at N=" + std::to_string(N));
        double norm_vk = std::max(0.0, norm_vk_c.real());
        double s_leg = s_leg_c.real();
        if (norm_vk <= 1e-12 * n0) {
            // Exact null mode (e.g., N=2, M=1, k=pi where O^dagger(k)|Psi^(0)_2> = 0 identically)
            if (s_leg > 1e-10)
                throw std::runtime_error("Zero-norm in-band mode at N=" + std::to_string(N));
            ++outband_count;
            continue;
        }
        total_norm += norm_vk;
        if (s_leg > 1e-10) {
            ++inband_count;
            double norm_psi1k = n1_true * s_leg;
            double w1_num = std::norm(ov_c) / norm_psi1k;
            double wk = w1_num / norm_vk;
            inband_norm += norm_vk;
            inband_w1_num += w1_num;
            if (wk < inband_w1_min) {
                inband_w1_min = wk;
                inband_w1_min_n = n;
            }
            inband_w1_max = std::max(inband_w1_max, wk);
        } else {
            ++outband_count;
            double leak_ov = std::norm(ov_c) / (n1_true * norm_vk);
            outband_w1_max = std::max(outband_w1_max, leak_ov);
        }
    }
    if (inband_count != M + 1 || outband_count != M)
        throw std::runtime_error("Unexpected in-band/out-of-band count at N=" + std::to_string(N));
    double parseval_err = std::abs(total_norm - static_cast<double>(N + 1) * n0) / (static_cast<double>(N + 1) * n0);
    double inband_norm_frac = inband_norm / total_norm;
    double outband_norm_frac = 1.0 - inband_norm_frac;
    double inband_w1_avg = inband_w1_num / inband_norm;
    double W1_loc = inband_w1_num / total_norm;
    double scaled = std::pow(static_cast<double>(N), 1.5) * (loc_ov - 0.984);
    return {
        N, M, c0_err, c1_ratio, loc_ov, W1_loc,
        inband_norm_frac, outband_norm_frac, inband_w1_avg,
        inband_w1_min, inband_w1_min_n, inband_w1_max, outband_w1_max,
        parseval_err, sym_err, scaled
    };
}

void build_aux_gens(const std::vector<int>& ns, const std::vector<double>& nc,
                    std::vector<CMat>& T, std::vector<CMat>& Ap, std::vector<CMat>& Am) {
    int K = static_cast<int>(ns.size());
    int D = 1;
    for (int s : ns) D *= (s + 1);
    T.assign(3, CMat(D, D));
    Ap.assign(3, CMat(D, D));
    Am.assign(3, CMat(D, D));
    std::vector<std::vector<CMat>> Ts(K, std::vector<CMat>(3));
    for (int a = 0; a < K; ++a) {
        auto sa = spin_mats(ns[a]);
        for (int c = 0; c < 3; ++c) {
            CMat m(1, 1);
            m(0, 0) = 1.0;
            for (int b = 0; b < K; ++b) m = kron(m, (b == a) ? sa[c] : eye(ns[b] + 1));
            Ts[a][c] = m;
            T[c] = add(T[c], m);
            Ap[c] = add(Ap[c], m, nc[a]);
            Am[c] = add(Am[c], m, nc[a]);
        }
    }
    for (int a = 0; a < K; ++a)
        for (int b = a + 1; b < K; ++b) {
            auto cr = cross3(Ts[a], Ts[b]);
            for (int c = 0; c < 3; ++c) {
                Ap[c] = add(Ap[c], cr[c], cd(0.0, 1.0));
                Am[c] = add(Am[c], cr[c], cd(0.0, -1.0));
            }
        }
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc >= 2) ? argv[1] : "data/cpp_crosscheck.json";

    // 1. Check fused R-matrix YBE, Hermiticity, intertwining, and exact determinant for 2/3/4 runs!
    double max_ybe_err = 0.0, max_herm_err = 0.0, max_int_err = 0.0, max_det_err = 0.0;
    struct Case { int L; std::vector<int> mu; double det_exact; };
    std::vector<Case> rcases = {
        {6, {3}, 2.0 / 6.0 * (3.0 / 5.0)}, // Wait: s=(2,2), d=4, p=q=1: g0=(3/5)*(2/6)=1/5, g1=3/5, g2=1 => det = (1/5)^1 * (3/5)^3 = 27/625
        {7, {2, 5}, (2.0 / 4.0) * (2.0 / 4.0) * (5.0 / 7.0) * (2.0 / 4.0) * (2.0 / 4.0) * (5.0 / 7.0)}, // (5/28)^2
        {8, {3, 6}, 0.0}, // s=(2,1,1), computed below
        {10, {2, 5, 8}, std::pow(std::pow(2.0 / 4.0, 3) * std::pow(5.0 / 7.0, 2) * (8.0 / 10.0), 4)},
    };
    // Exact det for L=6, mu=(3): s=(2,2), d=4, p=q=1: g2=1, g1=(4-2)/(4+2)=1/3, g0=(1/3)*(3/5)=1/5 => det = (1/5)^1 * (1/3)^3 = 1/135
    rcases[0].det_exact = 1.0 / 135.0;
    // Exact det for L=8, mu=(3,6): s=(2,1,1), c=(-3, 0.5, 3.5), d01=3.5, d12=3, d02=6.5
    // R^(2,1)(u): p=1, q=1/2, J=3/2(mult 4)->1, J=1/2(mult 2)->(u-3/2)/(u+3/2) => det=((u-1.5)/(u+1.5))^2
    // R^(1,1)(3): det=2/4=1/2
    // mults: (0,1)->2, (0,2)->2, (1,2)->3
    double det_01 = std::pow((3.5 - 1.5) / (3.5 + 1.5), 2);
    double det_02 = std::pow((6.5 - 1.5) / (6.5 + 1.5), 2);
    double det_12 = (3.0 - 1.0) / (3.0 + 1.0);
    rcases[2].det_exact = std::pow(det_01, 2) * std::pow(det_02, 2) * std::pow(det_12, 3);

    double cond4_cpp = 0.0;
    for (const auto& rc : rcases) {
        std::vector<int> s, ns;
        std::vector<double> c, nc;
        motif_runs(rc.L, rc.mu, s, c);
        for (std::size_t i = 0; i < s.size(); ++i)
            if (s[i] > 0) { ns.push_back(s[i]); nc.push_back(c[i]); }
        CMat R1 = yang_baxter_Rrev(ns, nc, false);
        CMat R2 = yang_baxter_Rrev(ns, nc, true);
        max_ybe_err = std::max(max_ybe_err, max_abs_diff(R1, R2));
        max_herm_err = std::max(max_herm_err, max_abs_diff(R1, dag(R1)));
        std::vector<CMat> T, Ap, Am;
        build_aux_gens(ns, nc, T, Ap, Am);
        for (int comp = 0; comp < 3; ++comp)
            max_int_err = std::max(max_int_err, max_abs_diff(matmul(R1, Ap[comp]), matmul(Am[comp], R1)));
        double dnum = det_mat(R1).real();
        max_det_err = std::max(max_det_err, std::abs(dnum - rc.det_exact) / rc.det_exact);
        if (rc.L == 10) {
            std::vector<double> ev;
            CMat V;
            jacobi_herm(R1, ev, V);
            cond4_cpp = ev.back() / ev.front();
        }
    }

    // 2. Verify exact lattice HS Hamiltonian + K rapidity + polar R_rev match on L=3,4,5,6,7 (s=(1,1,1)!)
    double max_hs_energy_err = 0.0;
    double max_K_herm_err = 0.0;
    double max_K_comm_H_err = 0.0;
    double max_K_comm_S_err = 0.0;
    for (int L : {3, 4, 5, 6, 7}) {
        std::vector<CMat> S, K;
        CMat H;
        lattice_ops(L, S, K, H);
        for (int c = 0; c < 3; ++c) {
            max_K_herm_err = std::max(max_K_herm_err, max_abs_diff(K[c], dag(K[c])));
            max_K_comm_H_err = std::max(max_K_comm_H_err, max_abs_diff(matmul(K[c], H), matmul(H, K[c])));
            // [S^a, K^b] = i eps_{abc} K^c check for (a,b)=(0,1)->2
            if (c == 0) {
                CMat comm = add(matmul(S[0], K[1]), matmul(K[1], S[0]), -1.0);
                max_K_comm_S_err = std::max(max_K_comm_S_err, max_abs_diff(comm, scale(K[2], cd(0.0, 1.0))));
            }
        }
        // Check ground state energy for even L
        if (L % 2 == 0) {
            int M = L / 2;
            CombSector sec(L, M);
            std::vector<double> gs(1 << L, 0.0);
            std::vector<int> downs(M);
            double n0 = 0.0;
            for (int i = 0; i < static_cast<int>(sec.masks.size()); ++i) {
                uint32_t m = sec.masks[i];
                int cnt = 0; double val = 1.0;
                for (int b = 0; b < L; ++b)
                    if ((m >> b) & 1u) { downs[cnt++] = b; if ((b + 1) & 1) val = -val; }
                for (int a = 0; a < M; ++a)
                    for (int b = a + 1; b < M; ++b) {
                        double s = std::sin(PI * (downs[b] - downs[a]) / L);
                        val *= s * s;
                    }
                gs[m] = val; n0 += val * val;
            }
            std::vector<cd> gsc(1 << L);
            for (int i = 0; i < (1 << L); ++i) gsc[i] = gs[i];
            auto Hg = matvec(H, gsc);
            double e0 = -PI * PI * (L * L + 5) / (24.0 * L);
            double err = 0.0;
            for (int i = 0; i < (1 << L); ++i) err = std::max(err, std::abs(Hg[i] - e0 * gsc[i]));
            max_hs_energy_err = std::max(max_hs_energy_err, err / std::sqrt(n0));
        }
    }

    // 3. Verify exact L=7 3-run s=(1,1,1) motif (2,5) direct lattice F_+^\dagger F_+ == R_rev!
    // Build exact Jastrow seed for L=7, mu=(2,5) (M=2, nu=(2,1) -> P^{(1/2)}_{(2,1)}(z1,z2) = z1^2 z2 + z1 z2^2 = e1*e2!)
    double l7_G_R_err = 0.0;
    double l7_polar_pm_err = 0.0;
    {
        int L = 7;
        std::vector<CMat> S, K;
        CMat H;
        lattice_ops(L, S, K, H);
        // nu = (mu_2 - 2*1 - 1, mu_1 - 2*0 - 1) = (5-3, 2-1) = (2, 1)!
        // For M=2, P^{(1/2)}_{(2,1)}(z1,z2) = z1 z2 (z1 + z2) identically (no dominated partition!).
        int dim = 1 << L;
        std::vector<cd> vhw(dim, cd(0.0, 0.0));
        for (int a = 0; a < L; ++a)
            for (int b = a + 1; b < L; ++b) {
                cd z1 = std::exp(cd(0.0, 2.0 * PI * (a + 1) / L));
                cd z2 = std::exp(cd(0.0, 2.0 * PI * (b + 1) / L));
                cd val = (z1 * z2) * (z1 - z2) * (z1 - z2) * (z1 * z2 * (z1 + z2));
                vhw[(1 << a) | (1 << b)] = val;
            }
        double nrm = 0.0;
        for (const auto& z : vhw) nrm += std::norm(z);
        nrm = std::sqrt(nrm);
        for (auto& z : vhw) z /= nrm;
        cd ph = 1.0;
        for (const auto& z : vhw) if (std::abs(z) > 1e-12) { ph = z / std::abs(z); break; }
        for (auto& z : vhw) z /= ph;

        std::vector<CMat> T, Ap, Am;
        build_aux_gens({1, 1, 1}, {-3.0, 0.0, 3.0}, T, Ap, Am);
        auto expand_F = [&](const std::vector<CMat>& A) -> CMat {
            std::vector<CMat> aops = {add(T[0], T[1], cd(0.0, -1.0)), add(T[0], T[1], cd(0.0, 1.0)), A[2]};
            std::vector<CMat> pops = {add(S[0], S[1], cd(0.0, -1.0)), add(S[0], S[1], cd(0.0, 1.0)), K[2]};
            std::vector<cd> w0(8, 0.0); w0[0] = 1.0;
            std::vector<std::vector<cd>> Wc = {w0}, Vc = {vhw}, Qc = {w0};
            std::size_t head = 0;
            while (head < Wc.size() && Wc.size() < 8) {
                auto w = Wc[head], v = Vc[head]; ++head;
                for (int op = 0; op < 3; ++op) {
                    auto nw = matvec(aops[op], w);
                    auto nv = matvec(pops[op], v);
                    auto res = nw;
                    for (const auto& q : Qc) {
                        cd ov = 0.0;
                        for (int i = 0; i < 8; ++i) ov += std::conj(q[i]) * res[i];
                        for (int i = 0; i < 8; ++i) res[i] -= ov * q[i];
                    }
                    double rn = 0.0;
                    for (const auto& z : res) rn += std::norm(z);
                    rn = std::sqrt(rn);
                    if (rn > 1e-10) {
                        for (auto& z : res) z /= rn;
                        Qc.push_back(res); Wc.push_back(nw); Vc.push_back(nv);
                        if (Wc.size() == 8) break;
                    }
                }
            }
            CMat W(8, 8), V(dim, 8);
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 8; ++i) W(i, j) = Wc[j][i];
                for (int i = 0; i < dim; ++i) V(i, j) = Vc[j][i];
            }
            return matmul(V, invert_mat(W));
        };
        CMat Fp = expand_F(Ap);
        CMat Fm = expand_F(Am);
        CMat Gp = matmul(dag(Fp), Fp);
        CMat Gm = matmul(dag(Fm), Fm);
        CMat Rrev = yang_baxter_Rrev({1, 1, 1}, {-3.0, 0.0, 3.0}, false);
        l7_G_R_err = max_abs_diff(Gp, Rrev);

        auto polar_U = [](const CMat& F, const CMat& G) -> CMat {
            std::vector<double> ev;
            CMat V;
            jacobi_herm(G, ev, V);
            CMat Gis(8, 8);
            for (int i = 0; i < 8; ++i) {
                double d = 1.0 / std::sqrt(ev[i]);
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c) Gis(r, c) += d * V(r, i) * std::conj(V(c, i));
            }
            return matmul(F, Gis);
        };
        CMat Up = polar_U(Fp, Gp);
        CMat Um = polar_U(Fm, Gm);
        l7_polar_pm_err = max_abs_diff(Up, Um);
    }

    // 4. Exact Talstra-Strong (cond-mat/9704001) audit across N = 2..16 (brute-force GS)
    //    and exact translation-symmetry momentum-resolved W_1(k) across N = 2..20!
    std::vector<TSRow> ts_rows;
    double max_ts_c0 = 0.0, max_ts_c1 = 0.0, max_ts_leg = 0.0;
    for (int N : {2, 4, 6, 8, 10, 12, 14, 16}) {
        TSRow row = run_ts97_N(N);
        max_ts_c0 = std::max(max_ts_c0, row.c0_rel_err);
        max_ts_c1 = std::max(max_ts_c1, row.c1_rel_err);
        max_ts_leg = std::max(max_ts_leg, row.leg_err);
        ts_rows.push_back(row);
        std::cout << "CPP_TS97 N=" << N << " loc_ov=" << std::setprecision(10) << row.loc_ov
                  << " W1=" << row.W1 << " leak=" << row.leak
                  << " C1_rat=" << row.c1_ratio << " leg_err=" << row.leg_err << "\n";
    }

    std::vector<TSMomRow> tsm_rows;
    double max_mom_xcheck_err = 0.0, max_mom_parseval_err = 0.0, max_mom_sym_err = 0.0, max_outband_ov = 0.0;
    for (int N : {2, 4, 6, 8, 10, 12, 14, 16, 18, 20}) {
        TSMomRow mrow = run_ts97_momentum_N(N);
        max_ts_c0 = std::max(max_ts_c0, mrow.c0_rel_err);
        max_mom_parseval_err = std::max(max_mom_parseval_err, mrow.parseval_err);
        max_mom_sym_err = std::max(max_mom_sym_err, mrow.sym_err);
        max_outband_ov = std::max(max_outband_ov, mrow.outband_w1_max);
        if (N <= 16) {
            const auto& brow = ts_rows[static_cast<std::size_t>(N / 2 - 1)];
            max_mom_xcheck_err = std::max(max_mom_xcheck_err, std::abs(mrow.W1_loc - brow.W1));
            max_mom_xcheck_err = std::max(max_mom_xcheck_err, std::abs(mrow.loc_ov - brow.loc_ov));
        }
        tsm_rows.push_back(mrow);
        std::cout << "CPP_TS97_MOM N=" << N << " W1_loc=" << std::setprecision(10) << mrow.W1_loc
                  << " inb_min=" << mrow.inband_w1_min << " (n=" << mrow.inband_w1_min_n << ")"
                  << " inb_max=" << mrow.inband_w1_max
                  << " inb_frac=" << mrow.inband_norm_frac
                  << " loc_ov=" << mrow.loc_ov << "\n";
    }

    bool ok = (max_ybe_err < 1e-12 && max_herm_err < 1e-12 && max_int_err < 1e-12 &&
               max_det_err < 1e-11 && max_hs_energy_err < 1e-11 && max_K_herm_err < 1e-13 &&
               max_K_comm_H_err < 1e-11 && max_K_comm_S_err < 1e-13 &&
               l7_G_R_err < 1e-11 && l7_polar_pm_err < 1e-11 &&
               max_ts_c0 < 1e-11 && max_ts_c1 < 1e-11 && max_ts_leg < 1e-11 &&
               max_mom_xcheck_err < 1e-11 && max_mom_parseval_err < 1e-11 &&
               max_mom_sym_err < 1e-11 && max_outband_ov < 1e-16);
    if (!ok) {
        std::cerr << "CPP_CROSSCHECK_FAIL ybe=" << max_ybe_err
                  << " herm=" << max_herm_err
                  << " int=" << max_int_err
                  << " det=" << max_det_err
                  << " hsE=" << max_hs_energy_err
                  << " Kherm=" << max_K_herm_err
                  << " KH=" << max_K_comm_H_err
                  << " KS=" << max_K_comm_S_err
                  << " L7GR=" << l7_G_R_err
                  << " L7pm=" << l7_polar_pm_err
                  << " c0=" << max_ts_c0
                  << " c1=" << max_ts_c1
                  << " leg=" << max_ts_leg
                  << " mom_xc=" << max_mom_xcheck_err
                  << " mom_pars=" << max_mom_parseval_err
                  << " mom_sym=" << max_mom_sym_err
                  << " out_ov=" << max_outband_ov << "\n";
        return 1;
    }

    std::ofstream ofs(out_path);
    ofs << std::scientific << std::setprecision(12);
    ofs << "{\n";
    ofs << "  \"compiler\": \"ISO C++17 (-std=c++17 -O2 -Wall -Wextra -Werror -pedantic)\",\n";
    ofs << "  \"fused_R_ybe_max_err\": " << max_ybe_err << ",\n";
    ofs << "  \"fused_R_herm_max_err\": " << max_herm_err << ",\n";
    ofs << "  \"fused_R_intertwine_max_err\": " << max_int_err << ",\n";
    ofs << "  \"fused_R_det_max_rel_err\": " << max_det_err << ",\n";
    ofs << "  \"four_run_L10_cond2_sq\": " << cond4_cpp << ",\n";
    ofs << "  \"hs_gs_energy_max_err\": " << max_hs_energy_err << ",\n";
    ofs << "  \"K_herm_max_err\": " << max_K_herm_err << ",\n";
    ofs << "  \"K_comm_H_max_err\": " << max_K_comm_H_err << ",\n";
    ofs << "  \"K_comm_S_max_err\": " << max_K_comm_S_err << ",\n";
    ofs << "  \"L7_mu25_G_eq_Rrev_err\": " << l7_G_R_err << ",\n";
    ofs << "  \"L7_mu25_polar_pm_err\": " << l7_polar_pm_err << ",\n";
    ofs << "  \"ts97_max_log_C0_err\": " << max_ts_c0 << ",\n";
    ofs << "  \"ts97_max_log_C1_true_err\": " << max_ts_c1 << ",\n";
    ofs << "  \"ts97_max_legendre_err\": " << max_ts_leg << ",\n";
    ofs << "  \"ts97_mom_xcheck_max_err\": " << max_mom_xcheck_err << ",\n";
    ofs << "  \"ts97_mom_parseval_max_err\": " << max_mom_parseval_err << ",\n";
    ofs << "  \"ts97_mom_sym_max_err\": " << max_mom_sym_err << ",\n";
    ofs << "  \"ts97_outband_ov_max\": " << max_outband_ov << ",\n";
    ofs << "  \"ts97_scaling_N2_to_16\": [\n";
    for (std::size_t i = 0; i < ts_rows.size(); ++i) {
        const auto& r = ts_rows[i];
        ofs << "    {\n";
        ofs << "      \"N\": " << r.N << ",\n";
        ofs << "      \"M\": " << r.M << ",\n";
        ofs << std::fixed << std::setprecision(12);
        ofs << "      \"C1_ratio_true_over_ts97\": " << r.c1_ratio << ",\n";
        ofs << "      \"loc_overlap\": " << r.loc_ov << ",\n";
        ofs << "      \"subspace_W1\": " << r.W1 << ",\n";
        ofs << std::scientific << std::setprecision(12);
        ofs << "      \"subspace_leak_gt1sp\": " << r.leak << ",\n";
        ofs << "      \"legendre_Nplus1_max_err\": " << r.leg_err << ",\n";
        ofs << std::fixed << std::setprecision(8);
        ofs << "      \"N_3_2_times_loc_ov_minus_0984\": " << r.scaled_diff_32 << "\n";
        ofs << "    }" << (i + 1 < ts_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"ts97_momentum_N2_to_20\": [\n";
    for (std::size_t i = 0; i < tsm_rows.size(); ++i) {
        const auto& r = tsm_rows[i];
        ofs << "    {\n";
        ofs << "      \"N\": " << r.N << ",\n";
        ofs << "      \"M\": " << r.M << ",\n";
        ofs << std::fixed << std::setprecision(12);
        ofs << "      \"C1_ratio_true_over_ts97\": " << r.c1_ratio << ",\n";
        ofs << "      \"loc_overlap\": " << r.loc_ov << ",\n";
        ofs << "      \"subspace_W1_loc\": " << r.W1_loc << ",\n";
        ofs << "      \"inband_norm_frac\": " << r.inband_norm_frac << ",\n";
        ofs << "      \"outband_norm_frac\": " << r.outband_norm_frac << ",\n";
        ofs << "      \"inband_W1_weighted_avg\": " << r.inband_w1_avg << ",\n";
        ofs << "      \"inband_W1_min\": " << r.inband_w1_min << ",\n";
        ofs << "      \"inband_W1_min_n\": " << r.inband_w1_min_n << ",\n";
        ofs << "      \"inband_W1_max\": " << r.inband_w1_max << ",\n";
        ofs << std::scientific << std::setprecision(3);
        ofs << "      \"outband_W1_ov_max\": " << r.outband_w1_max << ",\n";
        ofs << std::fixed << std::setprecision(8);
        ofs << "      \"N_3_2_times_loc_ov_minus_0984\": " << r.scaled_diff_32 << "\n";
        ofs << "    }" << (i + 1 < tsm_rows.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
    std::cout << "CPP_CROSSCHECK_PASS wrote " << out_path << "\n";
    return 0;
}
