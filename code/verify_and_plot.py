#!/usr/bin/env python3
"""
Independent computational certification and figure generation for:
"Weak Domain Walls, Disorder Chaos, and Spin-Glass Susceptibility in Gaussian
Edwards-Anderson Strips"

Paper repository: https://github.com/yspennstate/edwards-anderson-strip-chaos
Math Brain method: https://github.com/yspennstate/math-brain-public
Math Brain paper:  https://doi.org/10.5281/zenodo.24156239
Brain Framework:   https://github.com/yspennstate/brain-framework-public

Batch-vectorized exact bitwise max-plus DP, exact log-space finite-temperature
transfer matrices, 50-digit python-flint ARB certifications, tilted importance
sampling, and exact 31-bit rounded conditional-table FPGA sampler validation.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import flint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special


# ---------------------------------------------------------------------------
# Paths & Matplotlib Publication Style (pure black text, vector PDF)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "tex" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "axes.edgecolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "legend.edgecolor": "#000000",
    "legend.framealpha": 0.92,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
})

C_BLUE = "#1b4f72"
C_RED = "#922b21"
C_GREEN = "#1e8449"
C_AMBER = "#b9770e"
C_PURPLE = "#6c3483"
C_GRAY = "#566573"


# ---------------------------------------------------------------------------
# Analytical helper functions
# ---------------------------------------------------------------------------
def F_profile(s: np.ndarray | float) -> np.ndarray | float:
    s_arr = np.asarray(s, dtype=np.float64)
    out = np.empty_like(s_arr)
    small = np.abs(s_arr) < 1e-5
    xs = s_arr[small]
    out[small] = 1.0 - xs / 3.0 + xs**2 / 12.0 - xs**3 / 60.0
    xl = s_arr[~small]
    out[~small] = 2.0 * (xl - 1.0 + np.exp(-xl)) / (xl**2)
    return float(out) if np.ndim(s) == 0 else out


def H2_kernel(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.asarray(z, dtype=np.float64)
    az = np.abs(z_arr)
    out = np.empty_like(az)
    small = az < 1e-3
    xs = az[small]
    out[small] = 2.0 / 3.0 - (4.0 / 15.0) * xs**2 + (8.0 / 105.0) * xs**4
    xl = az[~small]
    big = xl > 20.0
    out_l = np.empty_like(xl)
    xm = xl[~big]
    out_l[~big] = 2.0 * (xm / np.tanh(xm) - 1.0) / (np.sinh(xm) ** 2)
    xb = xl[big]
    out_l[big] = 8.0 * (xb - 1.0) * np.exp(-2.0 * xb)
    out[~small] = out_l
    return float(out) if np.ndim(z) == 0 else out


def C_cov_quad(t: float, k: float, n_gl: int = 64) -> float:
    r"""
    Exact Gauss-Legendre evaluation of
    C(t, k) = 16 \iint_{y,r>0, y+r<1} (1-y-r) r e^{-t(r+2y)} (e^{ky}-1) dr dy.
    """
    if k == 0.0:
        return 0.0
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    y = u[:, None]
    v = u[None, :]
    om = 1.0 - y
    r = om * v
    integrand = (
        16.0 * (om**3) * (1.0 - v) * v
        * np.exp(-t * (2.0 * y + r))
        * np.expm1(k * y)
    )
    return float(np.sum(wu[:, None] * wu[None, :] * integrand))


# ---------------------------------------------------------------------------
# Batch-Vectorized Bitwise Max-Plus & Exact Gibbs Transfer Engine
# ---------------------------------------------------------------------------
def build_spin_tables(w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      spins: (2^w, w) int8 in {-1, +1}
      vprod: (2^w, w-1) int8 vertical bond products
      seam_prod: (2^w, 2^w, w) float64 spins[a, r] * spins[b, r]
    """
    S = 1 << w
    idx = np.arange(S, dtype=np.int32)
    spins = np.empty((S, w), dtype=np.int8)
    for r in range(w):
        spins[:, r] = np.where((idx >> r) & 1, 1, -1)
    vprod = spins[:, :-1] * spins[:, 1:] if w > 1 else np.empty((S, 0), dtype=np.int8)
    seam_prod = (spins[:, None, :] * spins[None, :, :]).astype(np.float64)
    return spins, vprod, seam_prod


def bitwise_step_batch(
    dp: np.ndarray, h_seam: np.ndarray, v_next: np.ndarray, w: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized O(B * w * 2^w) max-plus propagation across one seam.
      dp: (..., S)
      h_seam: (..., w)
      v_next: (..., S)
    """
    S = 1 << w
    idx = np.arange(S, dtype=np.int32)
    cur = dp.copy()
    prev = np.broadcast_to(idx, cur.shape).copy()
    for r in range(w):
        partner = idx ^ (1 << r)
        J = h_seam[..., r : r + 1]
        kv = cur + J
        fv = cur[..., partner] - J
        fl = fv > kv
        cur = np.where(fl, fv, kv)
        prev = np.where(fl, prev[..., partner], prev)
    return cur + v_next, prev


def dp_clamped_and_free_batch(
    Jh: np.ndarray, Jv: np.ndarray, spins: np.ndarray, vprod: np.ndarray,
    need_free: bool = True, need_clamped: bool = True,
) -> dict:
    """
    Vectorized exact ground states for a batch of B strips of shape n x w.
      Jh: (B, n-1, w), Jv: (B, n, w-1)
    """
    B, L, w = Jh.shape
    n = L + 1
    S = 1 << w
    all_plus = S - 1
    all_minus = 0
    b_idx = np.arange(B, dtype=np.int32)

    if w > 1:
        v_scores = np.einsum("bnk,sk->bns", Jv, vprod.astype(np.float64))
    else:
        v_scores = np.zeros((B, n, S), dtype=np.float64)

    out = {}
    if need_free:
        dp_f = v_scores[:, 0, :].copy()
        bp_f = np.empty((L, B, S), dtype=np.int32)
        for c in range(L):
            dp_f, bp_f[c] = bitwise_step_batch(dp_f, Jh[:, c, :], v_scores[:, c + 1, :], w)
        st = np.argmax(dp_f, axis=1)
        states = np.empty((B, n), dtype=np.int32)
        states[:, n - 1] = st
        for c in range(L - 1, -1, -1):
            st = bp_f[c, b_idx, st]
            states[:, c] = st
        free_sp = spins[states]  # (B, n, w)
        flip = free_sp[:, 0:1, 0:1] < 0
        free_sp = np.where(flip, -free_sp, free_sp)
        out["free_spins"] = free_sp

    if need_clamped:
        dp_c = np.full((B, S), -1e30, dtype=np.float64)
        dp_c[:, all_plus] = v_scores[:, 0, all_plus]
        bp_c = np.empty((L, B, S), dtype=np.int32)
        for c in range(L):
            dp_c, bp_c[c] = bitwise_step_batch(dp_c, Jh[:, c, :], v_scores[:, c + 1, :], w)
        D = 0.5 * np.abs(dp_c[:, all_plus] - dp_c[:, all_minus])

        def trace_all(end_val: int) -> np.ndarray:
            arr = np.empty((B, n), dtype=np.int32)
            cur = np.full(B, end_val, dtype=np.int32)
            arr[:, n - 1] = cur
            for c in range(L - 1, -1, -1):
                cur = bp_c[c, b_idx, cur]
                arr[:, c] = cur
            return spins[arr]

        sp_pp = trace_all(all_plus)
        sp_pm = trace_all(all_minus)
        h_diff = np.sum((sp_pp[:, :-1, :] * sp_pp[:, 1:, :]) != (sp_pm[:, :-1, :] * sp_pm[:, 1:, :]), axis=(1, 2))
        if w > 1:
            v_diff = np.sum((sp_pp[:, :, :-1] * sp_pp[:, :, 1:]) != (sp_pm[:, :, :-1] * sp_pm[:, :, 1:]), axis=(1, 2))
        else:
            v_diff = np.zeros(B, dtype=np.int64)
        out["D"] = D
        out["M_D"] = h_diff + v_diff
        out["H_D"] = h_diff
        out["clamped_pp"] = sp_pp
        out["clamped_pm"] = sp_pm
    return out


def top_slice_batch(
    Jh: np.ndarray, Jv: np.ndarray, spins: np.ndarray, vprod: np.ndarray,
    seams: np.ndarray, collect_m_hist: bool = False,
) -> dict:
    """
    Batch-vectorized exact Eq. (16) top-slice evaluation across specified seams
    of B strips (col 0 clamped all-+, col n-1 constant with free orientation).
    """
    B, L, w = Jh.shape
    n = L + 1
    S = 1 << w
    all_plus = S - 1
    all_minus = 0
    idx = np.arange(S, dtype=np.int32)
    b_idx = np.arange(B, dtype=np.int32)

    if w > 1:
        v_scores = np.einsum("bnk,sk->bns", Jv, vprod.astype(np.float64))
    else:
        v_scores = np.zeros((B, n, S), dtype=np.float64)

    # Forward DP: (n, B, S)
    fwd = np.empty((n, B, S), dtype=np.float64)
    fwd_bp = np.empty((L, B, S), dtype=np.int32)
    fwd[0] = -1e30
    fwd[0, :, all_plus] = v_scores[:, 0, all_plus]
    for c in range(L):
        fwd[c + 1], fwd_bp[c] = bitwise_step_batch(fwd[c], Jh[:, c, :], v_scores[:, c + 1, :], w)

    # Backward DP for both parities: (2, n, B, S)
    bwd = np.empty((2, n, B, S), dtype=np.float64)
    bwd_bp = np.empty((2, L, B, S), dtype=np.int32)
    bwd[:, n - 1] = -1e30
    bwd[0, n - 1, :, all_plus] = v_scores[:, n - 1, all_plus]
    bwd[1, n - 1, :, all_minus] = v_scores[:, n - 1, all_minus]
    for c in range(L - 1, -1, -1):
        # Broadcast Jh[:, c, :] and v_scores[:, c, :] across parity axis 0
        bwd[:, c], bwd_bp[:, c] = bitwise_step_batch(
            bwd[:, c + 1], Jh[None, :, c, :], v_scores[None, :, c, :], w
        )

    alpha_const = math.sqrt(2.0 / math.pi)
    n_seams = len(seams)
    lam_acc = np.zeros(B, dtype=np.float64)
    b_acc = np.zeros(B, dtype=np.float64)
    m_acc = np.zeros(B, dtype=np.float64)
    st_acc = np.zeros(B, dtype=np.float64)
    vtau_acc = np.zeros((B, max(w - 1, 1)), dtype=np.float64)
    m_hist: dict[int, float] = {}

    for c in seams:
        cur = fwd[c].copy()  # (B, S)
        bp_mid = np.empty((max(w - 1, 0), B, S), dtype=np.int32)
        for r in range(1, w):
            partner = idx ^ (1 << r)
            J = Jh[:, c, r : r + 1]
            kv = cur + J
            fv = cur[:, partner] - J
            fl = fv > kv
            cur = np.where(fl, fv, kv)
            bp_mid[r - 1] = np.where(fl, partner[None, :], idx[None, :])

        # Class +1: top product +1 -> s_right = s_mid; Class -1: s_right = s_mid ^ 1
        bwd_c1 = bwd[:, c + 1, :, :]                                # (2, B, S)
        sc_plus = cur[None, :, :] + bwd_c1                          # (2, B, S)
        sc_minus = cur[None, :, :] + bwd_c1[:, :, idx ^ 1]          # (2, B, S)

        best_s_p = np.argmax(sc_plus, axis=2)                       # (2, B)
        val_p = np.take_along_axis(sc_plus, best_s_p[:, :, None], axis=2)[:, :, 0]  # (2, B)
        win_p = np.argmax(val_p, axis=0)                            # (B,)
        A_plus = val_p[win_p, b_idx]

        best_s_m = np.argmax(sc_minus, axis=2)                      # (2, B)
        val_m = np.take_along_axis(sc_minus, best_s_m[:, :, None], axis=2)[:, :, 0]
        win_m = np.argmax(val_m, axis=0)                            # (B,)
        A_minus = val_m[win_m, b_idx]

        trans = win_p != win_m
        active = np.nonzero(trans)[0]
        if len(active) == 0:
            continue

        zt = 0.5 * (A_minus[active] - A_plus[active])
        w_val = alpha_const * np.exp(-0.5 * zt * zt)

        # Trace ONLY active strips (vectorized over active subset!)
        def trace_subset(par_vec: np.ndarray, smid_vec: np.ndarray, top_flip: bool) -> np.ndarray:
            sr = smid_vec ^ 1 if top_flip else smid_vec
            sl = smid_vec.copy()
            for r in range(w - 1, 0, -1):
                sl = bp_mid[r - 1, active, sl]
            full = np.empty((len(active), n), dtype=np.int32)
            full[:, c] = sl
            cur_l = sl
            for kk in range(c - 1, -1, -1):
                cur_l = fwd_bp[kk, active, cur_l]
                full[:, kk] = cur_l
            full[:, c + 1] = sr
            cur_r = sr
            for kk in range(c + 1, L):
                cur_r = bwd_bp[par_vec, kk, active, cur_r]
                full[:, kk + 1] = cur_r
            return spins[full]  # (len(active), n, w)

        sp1 = trace_subset(win_p[active], best_s_p[win_p[active], active], False)
        sp2 = trace_subset(win_m[active], best_s_m[win_m[active], active], True)
        hd = np.sum((sp1[:, :-1, :] * sp1[:, 1:, :]) != (sp2[:, :-1, :] * sp2[:, 1:, :]), axis=(1, 2))
        if w > 1:
            vd_mat = (sp1[:, :, :-1] * sp1[:, :, 1:]) != (sp2[:, :, :-1] * sp2[:, :, 1:])
            vd = np.sum(vd_mat, axis=(1, 2))
            vtau_acc[active] += w_val[:, None] * np.sum(vd_mat, axis=1)
        else:
            vd = np.zeros(len(active), dtype=np.int64)
        mt = hd + vd

        lam_acc[active] += w_val
        b_acc[active] += w_val * np.sqrt(mt / (2.0 * math.pi))
        m_acc[active] += w_val * mt
        st_acc[active] += np.where(mt == w, w_val, 0.0)
        if collect_m_hist:
            for mv, wv in zip(mt.tolist(), w_val.tolist()):
                m_hist[mv] = m_hist.get(mv, 0.0) + wv / (B * n_seams)

    return {
        "lambda_per_strip": lam_acc / n_seams,
        "b_per_strip": b_acc / n_seams,
        "m_per_strip": m_acc / n_seams,
        "straight_per_strip": st_acc / n_seams,
        "vtau_per_strip": vtau_acc / n_seams,
        "m_hist": m_hist,
    }


def logsumexp_axis(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def exact_gibbs_batch(
    Jh: np.ndarray, Jv: np.ndarray, T: float,
    spins: np.ndarray, vprod: np.ndarray, seam_prod: np.ndarray,
    need_Y: bool = True, return_tables: bool = False,
) -> dict:
    """
    Batch-vectorized exact finite-temperature transfer-matrix computation for B strips.
      Jh: (B, n-1, w), Jv: (B, n, w-1)
    """
    B, L, w = Jh.shape
    n = L + 1
    S = 1 << w
    beta = 1.0 / T
    all_plus = S - 1
    all_minus = 0

    if w > 1:
        v_en = np.einsum("bnk,sk->bns", Jv, vprod.astype(np.float64))  # (B, n, S)
    else:
        v_en = np.zeros((B, n, S), dtype=np.float64)

    alpha = np.empty((n, B, S), dtype=np.float64)
    alpha[0] = beta * v_en[:, 0, :]
    alpha[0] -= logsumexp_axis(alpha[0], axis=1)[:, None]

    bwd_trans = np.empty((L, B, S, S), dtype=np.float64)  # [c, b, s_{c+1}, s_c]
    for c in range(L):
        # seam_mat[b, l, r] = beta * sum_k Jh[b, c, k] * seam_prod[l, r, k]
        seam_mat = beta * np.einsum("bk,lrk->blr", Jh[:, c, :], seam_prod)
        lj_cond = alpha[c][:, :, None] + seam_mat  # (B, S_l, S_r)
        lj_c_shift = lj_cond - np.max(lj_cond, axis=1, keepdims=True)
        w_cond = np.exp(lj_c_shift)
        w_cond /= np.sum(w_cond, axis=1, keepdims=True)
        bwd_trans[c] = np.swapaxes(w_cond, 1, 2)  # (B, S_r, S_l)

        log_joint = lj_cond + beta * v_en[:, c + 1, :][:, None, :]
        alpha[c + 1] = logsumexp_axis(log_joint, axis=1)
        alpha[c + 1] -= logsumexp_axis(alpha[c + 1], axis=1)[:, None]

    p_last = np.exp(alpha[n - 1])
    p_last /= np.sum(p_last, axis=1, keepdims=True)

    D_mat = (spins @ spins.T).astype(np.float64)  # (S, S)
    D2 = D_mat * D_mat
    prob = p_last[:, :, None] * p_last[:, None, :]  # (B, S, S)
    M1 = prob * D_mat[None, :, :]
    S2 = np.sum(prob * D2[None, :, :], axis=(1, 2))
    for c in range(L - 1, -1, -1):
        P = bwd_trans[c]  # (B, S_prev, S_cur)
        prob = np.einsum("bji,bjk,bkl->bil", P, prob, P, optimize=True)
        M1_prev = np.einsum("bji,bjk,bkl->bil", P, M1, P, optimize=True)
        S2 = S2 + np.sum(prob * D2[None, :, :], axis=(1, 2)) + 2.0 * np.sum(M1_prev * D_mat[None, :, :], axis=(1, 2))
        M1 = M1_prev + prob * D_mat[None, :, :]
    X_n = S2 / ((n * w) ** 2)
    assert np.all(np.isfinite(X_n)), "Non-finite X_n in exact_gibbs_batch"

    out = {"X_n": X_n}
    if return_tables:
        out["p_last"] = p_last
        out["bwd_trans"] = bwd_trans

    if need_Y:
        lc = np.full((B, S), -1e30, dtype=np.float64)
        lc[:, all_plus] = beta * v_en[:, 0, all_plus]
        for c in range(L):
            seam_mat = beta * np.einsum("bk,lrk->blr", Jh[:, c, :], seam_prod)
            lj = lc[:, :, None] + seam_mat + beta * v_en[:, c + 1, :][:, None, :]
            lc = logsumexp_axis(lj, axis=1)
            lc -= np.max(lc, axis=1, keepdims=True)
        out["Y_T"] = np.tanh(0.5 * (lc[:, all_plus] - lc[:, all_minus])) ** 2
    return out


def exact_cross_replica_batch(
    p_last_1: np.ndarray, bwd_1: np.ndarray,
    p_last_2: np.ndarray, bwd_2: np.ndarray,
    spins: np.ndarray,
) -> np.ndarray:
    L = bwd_1.shape[0]
    n = L + 1
    w = spins.shape[1]
    D_mat = (spins @ spins.T).astype(np.float64)
    D2 = D_mat * D_mat
    prob = p_last_1[:, :, None] * p_last_2[:, None, :]
    M1 = prob * D_mat[None, :, :]
    S2 = np.sum(prob * D2[None, :, :], axis=(1, 2))
    for c in range(L - 1, -1, -1):
        P1 = bwd_1[c]
        P2 = bwd_2[c]
        prob = np.einsum("bji,bjk,bkl->bil", P1, prob, P2, optimize=True)
        M1_prev = np.einsum("bji,bjk,bkl->bil", P1, M1, P2, optimize=True)
        S2 = S2 + np.sum(prob * D2[None, :, :], axis=(1, 2)) + 2.0 * np.sum(M1_prev * D_mat[None, :, :], axis=(1, 2))
        M1 = M1_prev + prob * D_mat[None, :, :]
    out_val = S2 / ((n * w) ** 2)
    assert np.all(np.isfinite(out_val)), "Non-finite X_cross in exact_cross_replica_batch"
    return out_val


def brute_force_X_n(Jh: np.ndarray, Jv: np.ndarray, T: float) -> float:
    n = Jv.shape[0]
    w = Jh.shape[1]
    N = n * w
    beta = 1.0 / T
    idx = np.arange(1 << N, dtype=np.int32)
    sp = np.empty((1 << N, n, w), dtype=np.int8)
    for k in range(N):
        sp[:, k // w, k % w] = np.where((idx >> k) & 1, 1, -1)
    score = np.sum(sp[:, :-1, :] * sp[:, 1:, :] * Jh[None, :, :], axis=(1, 2))
    if w > 1:
        score = score + np.sum(sp[:, :, :-1] * sp[:, :, 1:] * Jv[None, :, :], axis=(1, 2))
    lw = beta * score
    lw -= np.max(lw)
    wt = np.exp(lw)
    wt /= np.sum(wt)
    flat = sp.reshape(-1, N).astype(np.float64)
    corr = (flat.T * wt) @ flat
    return float(np.mean(corr**2))


# ---------------------------------------------------------------------------
# Part 1: 50-Digit ARB Exact Certifications
# ---------------------------------------------------------------------------
def run_part1_arb() -> dict:
    print("=== Part 1: 50-digit python-flint ARB Analytical Certifications ===", flush=True)
    flint.ctx.dps = 55
    pi = flint.arb.pi()
    r1 = (flint.arb(2) / pi).sqrt()
    b1 = flint.arb(1) / pi
    phi0 = flint.arb(1) / (flint.arb(2) * pi).sqrt()
    alpha = flint.arb(2) * phi0
    assert (r1 - alpha).abs_upper() < flint.arb("1e-50")

    F_vals = {}
    for sv in [0.5, 1.0, 2.0, 4.0, 8.0]:
        s = flint.arb(str(sv))
        F_arb = flint.arb(2) * (s - 1 + (-s).exp()) / (s * s)
        F_vals[str(sv)] = float(F_arb)
        assert abs(F_profile(sv) - float(F_arb)) < 1e-14

    def sech2(u):
        c = u.cosh()
        return flint.acb(1) / (c * c)

    h2_errs = []
    h2_tail_bounds = []
    for zv in [0.0, 0.5, 1.5, 3.0]:
        z = flint.acb(str(zv))
        integ = flint.acb.integral(
            lambda u, _: sech2(u) * sech2(u + z),
            flint.acb(-25), flint.acb(25), rel_tol=flint.arb("1e-35"),
        ).real * flint.arb("0.5")
        # Analytic truncation tail bound: on |u| >= 25, 0.5 * sech^2(u) sech^2(u+z) <= 8 exp(2|z| - 4|u|),
        # so the sum of both tails is <= 4 * exp(2|z| - 100).
        tail_bnd = flint.arb(4) * (flint.arb(2) * flint.arb(str(abs(zv))) - flint.arb(100)).exp()
        if zv == 0.0:
            exact = flint.arb(2) / flint.arb(3)
        else:
            zr = flint.arb(str(zv))
            sh = zr.sinh()
            exact = flint.arb(2) * (zr * zr.cosh() / sh - 1) / (sh * sh)
        err = float(((integ - exact).abs_upper() + tail_bnd).upper())
        h2_errs.append(err)
        h2_tail_bounds.append(float(tail_bnd.upper()))
        assert err < 1e-18
        assert abs(H2_kernel(zv) - float(exact)) < 1e-14

    def C_cov_arb(t_val: flint.arb, k_val: flint.arb) -> flint.arb:
        t = flint.acb(t_val)
        k = flint.acb(k_val)

        def outer(y, _):
            L = flint.acb(1) - y
            x = t * L
            Iy = (x - 2 + (x + 2) * (-x).exp()) / (t * t * t)
            return flint.acb(16) * ((k * y).exp() - 1) * (-flint.acb(2) * t * y).exp() * Iy

        return flint.acb.integral(
            outer, flint.acb(0), flint.acb(1), rel_tol=flint.arb("1e-35")
        ).real

    # Exact 1D pushforward representation of Var(X_t) = C(t, 2t/3) = 16 int_0^2 g(x) e^{-tx} dx
    # and its derivative V'(t) = -16 int_0^2 x g(x) e^{-tx} dx in 55-digit ARB ball arithmetic.
    def var_and_deriv_arb(t_str: str) -> tuple[flint.arb, flint.arb]:
        t = flint.acb(t_str)
        a43 = flint.acb(4) / flint.acb(3)
        coef_43 = flint.acb(1) / (flint.acb(6) * a43 * a43 * (a43 - 1) * (a43 - 1))

        def g1(x):
            return x * x * (flint.acb(12) - flint.acb(13) * x) / flint.acb(96)

        def g2(x):
            return coef_43 * (a43 - x) ** 3 - ((flint.acb(2) - x) ** 3) / flint.acb(24)

        def g3(x):
            return -((flint.acb(2) - x) ** 3) / flint.acb(24)

        v1 = flint.acb.integral(lambda x, _: g1(x) * (-t * x).exp(), flint.acb(0), flint.acb(1), rel_tol=flint.arb("1e-35")).real
        v2 = flint.acb.integral(lambda x, _: g2(x) * (-t * x).exp(), flint.acb(1), a43, rel_tol=flint.arb("1e-35")).real
        v3 = flint.acb.integral(lambda x, _: g3(x) * (-t * x).exp(), a43, flint.acb(2), rel_tol=flint.arb("1e-35")).real
        d1 = flint.acb.integral(lambda x, _: x * g1(x) * (-t * x).exp(), flint.acb(0), flint.acb(1), rel_tol=flint.arb("1e-35")).real
        d2 = flint.acb.integral(lambda x, _: x * g2(x) * (-t * x).exp(), flint.acb(1), a43, rel_tol=flint.arb("1e-35")).real
        d3 = flint.acb.integral(lambda x, _: x * g3(x) * (-t * x).exp(), a43, flint.acb(2), rel_tol=flint.arb("1e-35")).real
        return flint.arb(16) * (v1 + v2 + v3), -flint.arb(16) * (d1 + d2 + d3)

    cov_checks = {}
    max_quad_err = 0.0
    for tv in [1.0, 2.0, 4.0, 6.0]:
        t_arb = flint.arb(str(tv))
        k_arb = (flint.arb(2) * t_arb) / flint.arb(3)
        c_exact = C_cov_arb(t_arb, k_arb)
        v_1d, _ = var_and_deriv_arb(str(tv))
        assert (c_exact - v_1d).abs_upper() < flint.arb("1e-30")
        c_num = C_cov_quad(tv, 2.0 * tv / 3.0)
        err = abs(float(c_exact) - c_num)
        max_quad_err = max(max_quad_err, err)
        assert err < 1e-13
        cov_checks[str(tv)] = {"var_X_t": float(c_exact), "quad_err": err}

    # Certified 55-digit ARB derivative sign bracket for unique maximum t_* in (1.251558121, 1.251558122)
    v_lo, dv_lo = var_and_deriv_arb("1.251558121")
    v_hi, dv_hi = var_and_deriv_arb("1.251558122")
    assert dv_lo > 0 and dv_hi < 0, f"Failed ARB derivative bracket: dv_lo={dv_lo}, dv_hi={dv_hi}"
    t_peak = 1.2515581217
    var_peak = float((v_lo + v_hi) / flint.arb(2))

    ts_grid = np.linspace(0.05, 10.5, 320)
    var_grid = np.array([C_cov_quad(float(t), float(2.0 * t / 3.0)) for t in ts_grid])

    stable_errs = []
    for dv, sv in [(0.5, 1.0), (0.5, 3.0), (1.0, 2.0)]:
        d_arb = flint.arb(str(dv))
        s_arb = flint.arb(str(sv))
        c_arb = flint.arb(2) * d_arb * flint.arb(2).sqrt()
        z_arb = c_arb * s_arb.sqrt() / flint.arb(2)
        u0 = z_arb.sqrt()
        eps_lo = flint.arb("1e-5")
        val1 = flint.acb.integral(
            lambda u, _: (-u * u - flint.acb(z_arb * z_arb) / (u * u)).exp(),
            flint.acb(eps_lo), flint.acb(u0), rel_tol=flint.arb("1e-30"),
        ).real
        val2 = flint.acb.integral(
            lambda u, _: (-u * u - flint.acb(z_arb * z_arb) / (u * u)).exp(),
            flint.acb(u0), flint.acb(25), rel_tol=flint.arb("1e-30"),
        ).real
        # Analytic lower and upper tails of (2/sqrt(pi)) int exp(-u^2 - z^2/u^2) du:
        # [0, eps_lo] <= eps_lo * exp(-z^2/eps_lo^2); [25, inf) <= exp(-625) / 25.
        tail_st = (flint.arb(2) / pi.sqrt()) * (
            eps_lo * (-(z_arb * z_arb) / (eps_lo * eps_lo)).exp()
            + (-flint.arb(625)).exp() / flint.arb(25)
        )
        lap = (flint.arb(2) / pi.sqrt()) * (val1 + val2)
        exact = (-c_arb * s_arb.sqrt()).exp()
        err = float(((lap - exact).abs_upper() + tail_st).upper())
        stable_errs.append(err)
        assert err < 1e-25

    phi1 = (-flint.arb("0.5")).exp() / (flint.arb(2) * pi).sqrt()
    p0 = flint.arb("0.5") * (flint.arb("0.5") / flint.arb(2).sqrt()).erfc()
    base_A = phi1 * p0 * p0
    assert base_A > (-flint.arb(4)).exp()
    A_w_table = {str(w): float(flint.arb(2) * phi1 * (base_A ** (w - 1))) for w in [1, 2, 3, 4, 6, 8]}

    one_minus_rho1_w2 = flint.arb(2) / flint.arb(3)
    gn, gw = np.polynomial.legendre.leggauss(64)
    gx = 4.0 * (gn + 1.0)
    gwx = 4.0 * gw
    fx_n = 4.0 * (np.exp(-0.5 * gx**2) / math.sqrt(2.0 * math.pi)) * special.erfc(gx / math.sqrt(2.0))
    p1_w2_exact = float(np.sum(
        (gwx * fx_n)[:, None] * (gwx * fx_n)[None, :]
        * special.erfc((gx[:, None] + gx[None, :]) / math.sqrt(2.0))
    ))
    print(f"  r_1={float(r1):.10f}, b_1={float(b1):.10f}, base_A={float(base_A):.8f} > e^-4", flush=True)
    print(f"  Var(X_t) peak={var_peak:.8f} at t={t_peak:.4f}, quad err={max_quad_err:.2e}", flush=True)
    print(f"  1-rho_1(2)=2/3, p_1(2)={p1_w2_exact:.10f}, H2 err={max(h2_errs):.2e}, stable err={max(stable_errs):.2e}", flush=True)

    return {
        "r1": float(r1), "b1": float(b1), "phi1": float(phi1), "p0": float(p0),
        "base_A": float(base_A), "A_w": A_w_table, "F_vals": F_vals,
        "max_H2_arb_err": max(h2_errs), "max_H2_tail_bound": max(h2_tail_bounds),
        "max_stable_arb_err": max(stable_errs),
        "cov_checks": cov_checks, "max_cov_quad_err": max_quad_err,
        "var_X_peak": var_peak, "t_var_peak": t_peak,
        "t_var_peak_bracket": [1.251558121, 1.251558122],
        "dv_at_bracket": [float(dv_lo), float(dv_hi)],
        "one_minus_rho1_w2": float(one_minus_rho1_w2), "p1_w2_exact": p1_w2_exact,
        "ts_grid": ts_grid.tolist(), "var_grid": var_grid.tolist(),
    }


# ---------------------------------------------------------------------------
# Part 2: Batch-Vectorized Stationary Rates r_w, b_w, Twist D, Short Walls
# ---------------------------------------------------------------------------
def run_part2_rates_and_twist(rng: np.random.Generator) -> dict:
    print("=== Part 2: Batch Bitwise DP — Rates r_w, b_w, Twist D, Short Walls ===", flush=True)
    rates = {}
    nu2_hist = {}
    cfg_rates = [
        (1, 64, np.arange(8, 55, 2), 512),
        (2, 64, np.arange(12, 51, 2), 1024),
        (3, 64, np.arange(16, 47, 2), 512),
        (4, 64, np.arange(18, 45, 2), 384),
    ]
    for w, n, seams, B in cfg_rates:
        spins, vprod, _ = build_spin_tables(w)
        Jh = rng.standard_normal((B, n - 1, w))
        Jv = rng.standard_normal((B, n, max(w - 1, 0)))
        res = top_slice_batch(Jh, Jv, spins, vprod, seams=seams, collect_m_hist=(w == 2))
        if w == 2:
            nu2_hist = res["m_hist"]
        lam_s = res["lambda_per_strip"]
        b_s = res["b_per_strip"]
        mw_s = res["m_per_strip"]
        st_s = res["straight_per_strip"]
        vt_s = res["vtau_per_strip"]

        r_hat = float(np.mean(lam_s))
        r_se = float(np.std(lam_s, ddof=1) / math.sqrt(B))
        b_hat = float(np.mean(b_s))
        b_se = float(np.std(b_s, ddof=1) / math.sqrt(B))
        mw_hat = float(np.mean(mw_s))
        mw_se = float(np.std(mw_s, ddof=1) / math.sqrt(B))
        st_hat = float(np.mean(st_s))
        st_se = float(np.std(st_s, ddof=1) / math.sqrt(B))
        ratio_bm = math.sqrt(2.0 * math.pi) * b_hat / (math.sqrt(w) * r_hat)
        diff_lin = (b_s - (b_hat / r_hat) * lam_s) / r_hat
        ratio_se = float(math.sqrt(2.0 * math.pi / w) * np.std(diff_lin, ddof=1) / math.sqrt(B))

        s2pi = math.sqrt(2.0 / math.pi)
        assert mw_hat + 3 * mw_se + 1e-12 >= s2pi
        assert mw_hat - 3 * mw_se - 1e-12 <= s2pi * (2 * w - 1)
        assert r_hat - 3 * r_se - 1e-12 <= s2pi
        c_tau_v = [float(np.mean(vt_s[:, j]) / r_hat) for j in range(w - 1)] if w > 1 else []
        rates[str(w)] = {
            "r_w": r_hat, "r_se": r_se, "b_w": b_hat, "b_se": b_se,
            "m_nu": mw_hat, "m_nu_se": mw_se, "E0_m": mw_hat / r_hat,
            "straight_frac": st_hat / r_hat, "straight_se": st_se / r_hat,
            "sqrt2pi_b_over_sqrtw_r": ratio_bm, "ratio_se": ratio_se,
            "c_tau_vertical": c_tau_v,
        }
        print(f"  w={w}: r_w={r_hat:.5f}+/-{r_se:.5f}, b_w={b_hat:.5f}+/-{b_se:.5f}, "
              f"E0[m]={mw_hat/r_hat:.3f}, ratio={ratio_bm:.4f}, straight={st_hat/r_hat:.4f}", flush=True)

    assert abs(rates["1"]["r_w"] - math.sqrt(2.0 / math.pi)) < 3.5 * rates["1"]["r_se"] + 1e-12
    assert abs(rates["1"]["b_w"] - 1.0 / math.pi) < 3.5 * rates["1"]["b_se"] + 1e-12

    twist_data = {}
    for w, n, B in [(1, 128, 2000), (2, 128, 1500), (3, 96, 1200)]:
        spins, vprod, _ = build_spin_tables(w)
        Jh = rng.standard_normal((B, n - 1, w))
        Jv = rng.standard_normal((B, n, max(w - 1, 0)))
        Ds = dp_clamped_and_free_batch(Jh, Jv, spins, vprod, need_free=False, need_clamped=True)["D"]
        rw = rates[str(w)]["r_w"]
        scaled = (n - 1) * rw * Ds
        zs = np.linspace(0.0, 4.5, 91)
        cdf = np.array([float(np.mean(scaled <= z)) for z in zs])
        grid_ks_err = float(np.max(np.abs(cdf - (1.0 - np.exp(-zs)))))
        s_sorted = np.sort(scaled)
        f_exp = 1.0 - np.exp(-s_sorted)
        idx_k = np.arange(1, B + 1, dtype=np.float64)
        ks_err = float(max(np.max(np.abs(idx_k / B - f_exp)), np.max(np.abs((idx_k - 1.0) / B - f_exp))))
        twist_data[str(w)] = {
            "n": n, "n_samp": B,
            "mean_scaled_D": float(np.mean(scaled)),
            "se_scaled_D": float(np.std(scaled, ddof=1) / math.sqrt(B)),
            "ks_err": ks_err, "grid_ks_err": grid_ks_err, "zs": zs.tolist(), "cdf": cdf.tolist(),
        }
        print(f"  Twist w={w} (n={n}): E[L r_w D]={np.mean(scaled):.4f} (1.0), exact KS={ks_err:.5f} (grid={grid_ks_err:.4f})", flush=True)

    short_wall = {}
    for w, B in [(1, 1500), (2, 1500), (3, 1500), (4, 1200), (5, 800), (6, 512)]:
        n = 10
        spins, vprod, _ = build_spin_tables(w)
        Jh = rng.standard_normal((B, n - 1, w))
        Jv = rng.standard_normal((B, n, max(w - 1, 0)))
        res = dp_clamped_and_free_batch(Jh, Jv, spins, vprod, need_free=False, need_clamped=True)
        Ds, MDs = res["D"], res["M_D"]
        u_q = float(np.quantile(Ds, 0.25))
        mask = Ds <= u_q
        p_straight = float(np.mean(MDs == w))
        p_short_uncond = float(np.mean(MDs <= math.floor(1.15 * w)))
        p_short_cond = float(np.mean(MDs[mask] <= math.floor(1.15 * w)))
        short_wall[str(w)] = {
            "n": n, "n_samp": B,
            "mean_MD_over_w": float(np.mean(MDs) / w),
            "p_straight": p_straight,
            "p_short_uncond": p_short_uncond,
            "p_short_cond": p_short_cond,
            "p_short_cond_se": float(math.sqrt(max(p_short_cond * (1.0 - p_short_cond), 1e-6) / np.sum(mask))),
        }
        print(f"  Short-wall w={w} (n=10): E[M_D]/w={np.mean(MDs)/w:.3f}, "
              f"P(M_D=w)={p_straight:.4f}, P(M_D<=1.15w|D<=q25)={p_short_cond:.4f}", flush=True)

    return {"rates": rates, "twist": twist_data, "short_wall": short_wall, "nu2_hist": nu2_hist}


# ---------------------------------------------------------------------------
# Part 3: Batch OU Bond-Rotation Chaos & 1/2-Stable Spectral Law
# ---------------------------------------------------------------------------
def run_part3_chaos_and_spectral(rng: np.random.Generator, rates: dict) -> dict:
    print("=== Part 3: OU Bond-Rotation Overlap & 1/2-Stable Spectral Law ===", flush=True)
    hs = [0.25, 0.5, 1.0, 1.5, 2.5, 4.0]
    chaos = {}
    spectral = {}
    for w, n, B in [(1, 128, 1600), (2, 96, 1200), (3, 64, 800)]:
        spins, vprod, _ = build_spin_tables(w)
        bw = rates[str(w)]["b_w"]
        L = n - 1
        c1, c2 = n // 4, (3 * n) // 4
        d_frac = (c2 - c1) / n
        Jhs = rng.standard_normal((B, L, w))
        Jvs = rng.standard_normal((B, n, max(w - 1, 0)))
        Zhs = rng.standard_normal((B, L, w))
        Zvs = rng.standard_normal((B, n, max(w - 1, 0)))

        base_sp = dp_clamped_and_free_batch(Jhs, Jvs, spins, vprod, need_free=True, need_clamped=False)["free_spins"]
        base_prod = base_sp[:, c1, 0] * base_sp[:, c2, 0]

        r2_means, r2_ses, spec_means, spec_ses, s_vals = [], [], [], [], []
        for h in hs:
            a = h / (L * bw)
            ca, sa = math.cos(a), math.sin(a)
            sp_a = dp_clamped_and_free_batch(
                ca * Jhs + sa * Zhs, ca * Jvs + sa * Zvs, spins, vprod,
                need_free=True, need_clamped=False
            )["free_spins"]
            ov = np.mean(base_sp * sp_a, axis=(1, 2))
            r2 = ov * ov
            sp_corr = (base_prod * sp_a[:, c1, 0] * sp_a[:, c2, 0]).astype(np.float64)
            r2_means.append(float(np.mean(r2)))
            r2_ses.append(float(np.std(r2, ddof=1) / math.sqrt(B)))
            spec_means.append(float(np.mean(sp_corr)))
            spec_ses.append(float(np.std(sp_corr, ddof=1) / math.sqrt(B)))
            s_vals.append(float(-((n * bw) ** 2) * math.log(ca)))

        chaos[str(w)] = {
            "n": n, "n_samp": B, "hs": hs,
            "r2_mean": r2_means, "r2_se": r2_ses,
            "F2h": [float(F_profile(2.0 * h)) for h in hs],
        }
        spectral[str(w)] = {
            "n": n, "d": d_frac, "s_vals": s_vals,
            "laplace_mean": spec_means, "laplace_se": spec_ses,
            "exact": [float(math.exp(-2.0 * d_frac * math.sqrt(2.0 * s))) for s in s_vals],
        }
        print(f"  w={w} (n={n}): h=1.0 R^2={r2_means[2]:.4f} (F(2)={F_profile(2.0):.4f}), "
              f"spec={spec_means[2]:.4f} (exact {spectral[str(w)]['exact'][2]:.4f})", flush=True)
    return {"chaos": chaos, "spectral": spectral}


# ---------------------------------------------------------------------------
# Part 4: Batch Finite-T Susceptibility, Initial Slope, Cross-Replica & Cov
# ---------------------------------------------------------------------------
def run_part4_thermal_and_cov(rng: np.random.Generator, rates: dict, nu2_hist: dict) -> dict:
    print("=== Part 4: Exact Finite-T Transfer Matrix, Slope, Cross-Replica & Covariance ===", flush=True)
    bf_errs = []
    for (n_s, w_s) in [(4, 2), (3, 3), (5, 2)]:
        spins, vprod, sp_prod = build_spin_tables(w_s)
        Jh = rng.standard_normal((5, n_s - 1, w_s))
        Jv = rng.standard_normal((5, n_s, w_s - 1))
        X_tm = exact_gibbs_batch(Jh, Jv, 0.7, spins, vprod, sp_prod, need_Y=False)["X_n"]
        for k in range(5):
            X_bf = brute_force_X_n(Jh[k], Jv[k], 0.7)
            bf_errs.append(abs(float(X_tm[k]) - X_bf))
    max_bf_err = max(bf_errs)
    assert max_bf_err < 1e-12
    print(f"  Brute-force 2^(nw) exact check PASSED: max err = {max_bf_err:.2e}", flush=True)

    ts_list = [0.25, 0.5, 1.0, 2.0, 3.5, 6.0, 9.0]
    thermal = {}
    for w, n, B in [(1, 128, 1600), (2, 96, 1200), (3, 64, 800)]:
        spins, vprod, sp_prod = build_spin_tables(w)
        rw = rates[str(w)]["r_w"]
        L = n - 1
        Jhs = rng.standard_normal((B, L, w))
        Jvs = rng.standard_normal((B, n, max(w - 1, 0)))

        X_means, X_ses, X_vars, X_var_ses, Y_means, Y_ses = [], [], [], [], [], []
        for t_sc in ts_list:
            T = t_sc / (L * rw)
            res = exact_gibbs_batch(Jhs, Jvs, T, spins, vprod, sp_prod, need_Y=True)
            xs, ys = res["X_n"], res["Y_T"]
            xm = float(np.mean(xs))
            xv = float(np.var(xs, ddof=1))
            m4 = float(np.mean((xs - xm) ** 4))
            vse = float(math.sqrt(max(m4 - xv * xv, 0.0) / B))
            X_means.append(xm); X_ses.append(float(np.std(xs, ddof=1) / math.sqrt(B)))
            X_vars.append(xv); X_var_ses.append(vse)
            Y_means.append(float(np.mean(ys))); Y_ses.append(float(np.std(ys, ddof=1) / math.sqrt(B)))

        t_tiny = 0.02
        xs_tiny = exact_gibbs_batch(Jhs, Jvs, t_tiny / (L * rw), spins, vprod, sp_prod, need_Y=False)["X_n"]
        slope_norm = float(np.mean((1.0 - xs_tiny) / t_tiny))
        slope_se = float(np.std((1.0 - xs_tiny) / t_tiny, ddof=1) / math.sqrt(B))

        thermal[str(w)] = {
            "n": n, "n_samp": B, "ts": ts_list,
            "X_mean": X_means, "X_se": X_ses, "X_var": X_vars, "X_var_se": X_var_ses,
            "Y_mean": Y_means, "Y_se": Y_ses,
            "init_slope_over_Lrw": slope_norm, "init_slope_se": slope_se,
        }
        print(f"  Thermal w={w} (n={n}): t=2 X={X_means[3]:.4f} (F={F_profile(2.0):.4f}), "
              f"Var={X_vars[3]:.4f} (C={C_cov_quad(2.0, 4.0/3.0):.4f}), "
              f"Y={Y_means[3]:.4f} (e^-2={math.exp(-2):.4f}), slope/(L r_w)={slope_norm:.4f}+/-{slope_se:.4f}", flush=True)

    # Simultaneous thermal-bond cross-replica & disorder covariance at w=2, n=96, LT=3.0 (Theorem 9)
    w_c, n_c, B_c = 2, 96, 1600
    spins_c, vprod_c, sp_prod_c = build_spin_tables(w_c)
    L_c = n_c - 1
    tau_c = 3.0
    T_c = tau_c / L_c
    c_grid = [0.0, 0.6, 1.2, 2.4, 4.8, 8.0]

    gn, gw = np.polynomial.legendre.leggauss(64)
    g_pts = 4.0 * (gn + 1.0)
    g_wts = 4.0 * gw * 2.0 * (np.exp(-0.5 * g_pts**2) / math.sqrt(2.0 * math.pi))

    def predict_K_and_cov(tau_val: float, c_val: float) -> tuple[float, float, float]:
        r2_est = sum(nu2_hist.values())
        t_eff = r2_est * tau_val
        K_val = 0.0
        kap_val = 0.0
        for m_val, w_m in nu2_hist.items():
            dm = c_val * math.sqrt(m_val) * g_pts
            z = dm / tau_val
            zcoth = np.where(z < 1e-4, 1.0 + z * z / 3.0, z / np.tanh(np.maximum(z, 1e-12)))
            K_val += w_m * tau_val * float(np.sum(g_wts * zcoth))
            kap_val += w_m * tau_val * float(np.sum(g_wts * H2_kernel(z)))
        return float(F_profile(K_val)), C_cov_quad(t_eff, kap_val), K_val

    Jhs_c = rng.standard_normal((B_c, L_c, w_c))
    Jvs_c = rng.standard_normal((B_c, n_c, w_c - 1))
    Zhs_c = rng.standard_normal((B_c, L_c, w_c))
    Zvs_c = rng.standard_normal((B_c, n_c, w_c - 1))

    res0 = exact_gibbs_batch(Jhs_c, Jvs_c, T_c, spins_c, vprod_c, sp_prod_c, need_Y=False, return_tables=True)
    base_X, base_pl, base_bt = res0["X_n"], res0["p_last"], res0["bwd_trans"]

    cross_means, cross_ses, cross_pred = [], [], []
    cov_means, cov_ses, cov_pred = [], [], []
    for c_val in c_grid:
        if c_val == 0.0:
            rot_X = base_X
            cr_X = base_X
        else:
            a = c_val / L_c
            ca, sa = math.cos(a), math.sin(a)
            res_a = exact_gibbs_batch(
                ca * Jhs_c + sa * Zhs_c, ca * Jvs_c + sa * Zvs_c, T_c,
                spins_c, vprod_c, sp_prod_c, need_Y=False, return_tables=True
            )
            rot_X = res_a["X_n"]
            cr_X = exact_cross_replica_batch(base_pl, base_bt, res_a["p_last"], res_a["bwd_trans"], spins_c)
        cross_means.append(float(np.mean(cr_X)))
        cross_ses.append(float(np.std(cr_X, ddof=1) / math.sqrt(B_c)))
        b0 = base_X - np.mean(base_X)
        ba = rot_X - np.mean(rot_X)
        prod_c = b0 * ba
        cov_val = float(np.sum(prod_c) / (B_c - 1))
        cov_se = float(np.std(prod_c, ddof=1) / math.sqrt(B_c))
        cov_means.append(cov_val); cov_ses.append(cov_se)
        fp, cp, _ = predict_K_and_cov(tau_c, c_val)
        cross_pred.append(fp); cov_pred.append(cp)
        print(f"  Mixed w=2 LT=3 La={c_val:.1f}: E[X^x]={cross_means[-1]:.4f} (pred {fp:.4f}), "
              f"Cov={cov_val:.5f}+/-{cov_se:.5f} (pred {cp:.5f})", flush=True)

    return {
        "max_bf_err": max_bf_err,
        "thermal": thermal,
        "mixed_w2": {
            "w": w_c, "n": n_c, "tau": tau_c, "n_samp": B_c,
            "c_grid": c_grid,
            "cross_mean": cross_means, "cross_se": cross_ses, "cross_pred": cross_pred,
            "cov_mean": cov_means, "cov_se": cov_ses, "cov_pred": cov_pred,
            "r2_cal": float(sum(nu2_hist.values())),
        },
    }


# ---------------------------------------------------------------------------
# Part 5: Transverse Bulk Sensitivity, Perimeter Rigidity, p_1(w) & S_j
# ---------------------------------------------------------------------------
def run_part5_transverse_and_boundary(rng: np.random.Generator, rates: dict) -> dict:
    print("=== Part 5: Transverse Sensitivity, Perimeter Rigidity, p_1(w), & One-Step S_j ===", flush=True)
    trans = {}
    for w in [2, 3]:
        spins, vprod, _ = build_spin_tables(w)
        ns = [24, 48, 96] if w == 2 else [24, 48, 80]
        Bs = [3000, 3000, 3000] if w == 2 else [2000, 2000, 2000]
        n_probs, n_ses = [], []
        for n, B in zip(ns, Bs):
            mid = n // 2
            Jh = rng.standard_normal((B, n - 1, w))
            Jv = rng.standard_normal((B, n, w - 1))
            res = dp_clamped_and_free_batch(Jh, Jv, spins, vprod, need_free=False, need_clamped=True)
            sp1, sp2 = res["clamped_pp"], res["clamped_pm"]
            changed = (sp1[:, mid, 0] * sp1[:, mid, 1]) != (sp2[:, mid, 0] * sp2[:, mid, 1])
            p = float(np.mean(changed))
            n_probs.append(float(n * p))
            n_ses.append(float(n * math.sqrt(max(p * (1.0 - p), 1e-8) / B)))
        trans[str(w)] = {
            "ns": ns, "n_prob": n_probs, "n_se": n_ses,
            "c_tau_pred": rates[str(w)]["c_tau_vertical"][0],
        }
        print(f"  Transverse w={w} (row 1-2): n*P at {ns} = {[round(x,3) for x in n_probs]} "
              f"(pred c_tau={rates[str(w)]['c_tau_vertical'][0]:.3f})", flush=True)

    # 5B. One-prescribed-face perimeter single-change rigidity & Hamming nonexpansiveness
    perim_checked = 0
    perim_violations = 0
    hamming_violations = 0
    for w, m_steps, B in [(3, 3, 250), (4, 3, 200), (5, 3, 120)]:
        spins, vprod, _ = build_spin_tables(w)
        n = m_steps + 1
        S = 1 << w
        pins = np.arange(1, S, 2, dtype=np.int32)
        d = w - 1
        Jh = rng.standard_normal((B, m_steps, w))
        Jv = rng.standard_normal((B, n, w - 1))
        v_sc = np.einsum("bnk,sk->bns", Jv, vprod.astype(np.float64))
        dp = v_sc[:, 0, :].copy()
        bp = np.empty((m_steps, B, S), dtype=np.int32)
        for c in range(m_steps):
            dp, bp[c] = bitwise_step_batch(dp, Jh[:, c, :], v_sc[:, c + 1, :], w)
        # Reconstruct optimal spin config for every right pin across all B strips
        b_idx = np.arange(B, dtype=np.int32)
        pin_sp = {}
        pin_lvp = {}
        for p_st in pins:
            arr = np.empty((B, n), dtype=np.int32)
            cur = np.full(B, int(p_st), dtype=np.int32)
            arr[:, n - 1] = cur
            for c in range(m_steps - 1, -1, -1):
                cur = bp[c, b_idx, cur]
                arr[:, c] = cur
            sp = spins[arr]  # (B, n, w)
            pin_sp[int(p_st)] = sp
            pin_lvp[int(p_st)] = sp[:, 0, :-1] * sp[:, 0, 1:]
        for p_st in pins:
            sp1 = pin_sp[int(p_st)]
            vp1 = pin_lvp[int(p_st)]
            for j in range(d):
                mask = ((1 << w) - 1) ^ ((1 << (j + 1)) - 1)
                p2 = int(p_st ^ mask)
                if p2 < int(p_st):
                    continue
                sp2 = pin_sp[p2]
                vp2 = pin_lvp[p2]
                c_left = np.sum(vp1 != vp2, axis=1)
                c_top = np.sum((sp1[:, :-1, 0] * sp1[:, 1:, 0]) != (sp2[:, :-1, 0] * sp2[:, 1:, 0]), axis=1)
                c_bot = np.sum((sp1[:, :-1, w - 1] * sp1[:, 1:, w - 1]) != (sp2[:, :-1, w - 1] * sp2[:, 1:, w - 1]), axis=1)
                tot_p = c_left + c_top + c_bot
                perim_checked += B
                perim_violations += int(np.sum(tot_p != 1))
                hamming_violations += int(np.sum(c_left > 1))
    assert perim_violations == 0 and hamming_violations == 0
    print(f"  Perimeter rigidity & Hamming nonexpansiveness PASSED: {perim_checked} pin-pairs, 0 violations!", flush=True)

    # 5C. Exact radius-1 criterion check vs direct all-pin optimization
    p1_exact_matches = 0
    p1_total_checks = 0
    for w in [2, 3, 4]:
        spins, vprod, _ = build_spin_tables(w)
        S = 1 << w
        pins = np.arange(1, S, 2, dtype=np.int32)
        pin_sp = spins[pins]
        for _ in range(120):
            scale = 1.0 if (p1_total_checks % 2 == 0) else (1.0 / w)
            J1 = rng.standard_normal(w) * scale
            J2 = rng.standard_normal(w) * scale
            v = rng.standard_normal(w - 1)
            a1, a2 = np.abs(J1), np.abs(J2)
            c1 = np.minimum(np.cumsum(a1)[:-1], np.cumsum(a1[::-1])[:-1][::-1])
            c2 = np.minimum(np.cumsum(a2)[:-1], np.cumsum(a2[::-1])[:-1][::-1])
            crit = bool(np.all(np.abs(v) > (c1 + c2)))
            v_m = vprod[pins] @ v
            s1_mat = np.abs((pin_sp * J1[None, :]) @ pin_sp.T)
            s2_mat = np.abs((pin_sp * J2[None, :]) @ pin_sp.T)
            winners = set()
            for i1 in range(len(pins)):
                tot = s1_mat[i1][None, :] + s2_mat + v_m[None, :]
                winners.update(np.argmax(tot, axis=1).tolist())
            p1_total_checks += 1
            if crit == (len(winners) == 1):
                p1_exact_matches += 1
    assert p1_exact_matches == p1_total_checks
    print(f"  Radius-1 criterion exact vs all-pin optimization PASSED: {p1_exact_matches}/{p1_total_checks}", flush=True)

    # Tilted importance sampling for p_1(w) and 1 - rho_1(w)
    def sample_tilted_seam(w_s: int, n_draws: int, d_sp: float):
        rows = np.arange(w_s, dtype=np.float64)
        D_mat = d_sp * np.abs(rows[:, None] - rows[None, :])
        Z_mat = special.erfcx(D_mat / math.sqrt(2.0))
        log_Zr = np.sum(np.log(Z_mat), axis=1)
        log_Zr_max = float(np.max(log_Zr))
        Zr_rel = np.exp(log_Zr - log_Zr_max)
        sum_Zr_log = log_Zr_max + math.log(float(np.sum(Zr_rel)))
        probs_r = Zr_rel / np.sum(Zr_rel)

        r_draw = rng.choice(w_s, size=n_draws, p=probs_r)
        d_draw = D_mat[r_draw]
        a_out = np.empty((n_draws, w_s), dtype=np.float64)
        zero_mask = d_draw == 0.0
        a_out[zero_mask] = np.abs(rng.standard_normal(int(np.sum(zero_mask))))
        d_vec = d_draw[~zero_mask]
        accepted = np.empty_like(d_vec)
        rem = np.arange(len(d_vec))
        while len(rem) > 0:
            dr = d_vec[rem]
            cand = rng.exponential(1.0 / dr)
            ok = rng.random(len(rem)) <= np.exp(-0.5 * cand * cand)
            accepted[rem[ok]] = cand[ok]
            rem = rem[~ok]
        a_out[~zero_mask] = accepted

        cs = np.cumsum(a_out, axis=1)
        actual_r = np.argmax(cs >= 0.5 * cs[:, -1:], axis=1)
        valid = actual_r == r_draw
        log_wt = sum_Zr_log + np.sum(d_draw * a_out, axis=1)
        c_small = np.minimum(cs[:, :-1], cs[:, -1:] - cs[:, :-1])
        return c_small, log_wt, valid

    p1_table = {}
    rho1_table = {}
    for w_s in [2, 4, 6, 8, 12, 16, 24, 32]:
        n_is = 16384 if w_s <= 16 else 24576
        c1, lw1, v1 = sample_tilted_seam(w_s, n_is, d_sp=0.95)
        c2, lw2, v2 = sample_tilted_seam(w_s, n_is, d_sp=0.95)
        log_cond = np.sum(np.log(np.maximum(special.erfc((c1 + c2) / math.sqrt(2.0)), 1e-300)), axis=1)
        log_y = lw1 + lw2 + log_cond
        ok = v1 & v2
        m_ly = float(np.max(log_y[ok]))
        y_sc = np.where(ok, np.exp(np.clip(log_y - m_ly, -700, 0)), 0.0)
        mean_sc = float(np.mean(y_sc))
        se_sc = float(np.std(y_sc, ddof=1) / math.sqrt(n_is))
        log_p1 = m_ly + math.log(mean_sc)
        log_p1_se = se_sc / mean_sc
        p1_table[str(w_s)] = {
            "log_p1": log_p1, "log_p1_se": log_p1_se,
            "norm_cost": -log_p1 / (w_s * math.log(w_s)),
            "norm_se": log_p1_se / (w_s * math.log(w_s)),
        }

        c_r, lwr, vr = sample_tilted_seam(w_s, n_is, d_sp=0.55)
        log_cr = np.sum(np.log(np.maximum(special.erfc(c_r / math.sqrt(2.0)), 1e-300)), axis=1)
        log_yr = lwr + log_cr
        m_lr = float(np.max(log_yr[vr]))
        yr_sc = np.where(vr, np.exp(np.clip(log_yr - m_lr, -700, 0)), 0.0)
        mr_sc = float(np.mean(yr_sc))
        ser_sc = float(np.std(yr_sc, ddof=1) / math.sqrt(n_is))
        log_r1 = m_lr + math.log(mr_sc)
        log_r1_se = ser_sc / mr_sc
        rho1_table[str(w_s)] = {
            "log_1m_rho1": log_r1, "log_se": log_r1_se,
            "norm_cost": -log_r1 / (w_s * math.log(w_s)),
            "norm_se": log_r1_se / (w_s * math.log(w_s)),
        }
        print(f"  IS w={w_s:2d}: -log(p1)/(w log w)={p1_table[str(w_s)]['norm_cost']:.4f}+/-{p1_table[str(w_s)]['norm_se']:.4f}, "
              f"-log(1-rho1)/(w log w)={rho1_table[str(w_s)]['norm_cost']:.4f}+/-{rho1_table[str(w_s)]['norm_se']:.4f}", flush=True)

    assert abs(math.exp(rho1_table["2"]["log_1m_rho1"]) - 2.0 / 3.0) < 0.015

    # 5D. Exact one-step single-product law S_j (Proposition 2 / Theorem 35)
    s_var = 0.5
    Z_s = math.sqrt(2.0 * s_var / math.pi)
    sj_match = 0
    sj_total = 0
    for w_s in [2, 3, 4, 5]:
        spins, vprod, _ = build_spin_tables(w_s)
        S = 1 << w_s
        pins = np.arange(1, S, 2, dtype=np.int32)
        pin_sp = spins[pins]
        for _ in range(150):
            J = rng.standard_normal(w_s) * (1.0 if sj_total % 2 == 0 else 1.5 / w_s)
            v = rng.standard_normal(w_s - 1) * math.sqrt(s_var)
            v_sc = vprod[pins] @ v
            tot = np.abs((pin_sp * J[None, :]) @ pin_sp.T) + v_sc[None, :]
            win_vp = vprod[pins[np.argmax(tot, axis=1)]]
            varying_cols = np.where(np.any(win_vp != win_vp[0:1], axis=0))[0]
            direct_j = int(varying_cols[0] + 1) if len(varying_cols) == 1 else 0

            a = np.abs(J); av = np.abs(v)
            crit_j = 0
            for j in range(1, w_s):
                t = av[j - 1]; a1 = a[:j]; a2 = a[j:]
                if not (float(np.sum(a1)) > t and float(np.sum(a2)) > t):
                    continue
                ok = True
                for b in range(1, j):
                    if not (av[b - 1] > min(float(np.sum(a1[:b])), float(np.sum(a1[b:])) + t)):
                        ok = False; break
                if not ok:
                    continue
                for b in range(1, w_s - j):
                    if not (av[j + b - 1] > min(float(np.sum(a2[b:])), float(np.sum(a2[:b])) + t)):
                        ok = False; break
                if ok:
                    crit_j = j; break
            sj_total += 1
            if direct_j == crit_j:
                sj_match += 1
    assert sj_match == sj_total
    print(f"  One-step S_j exact criterion PASSED: {sj_match}/{sj_total}", flush=True)

    sj_is = {}
    for w_s in [8, 16, 32, 64, 128, 256]:
        n_is = 16384
        l_g = w_s // 2

        def draw_group_list(l_sz: int):
            n_pts = l_sz - 1
            ray = np.sqrt(-2.0 * s_var * np.log(rng.random((n_is, n_pts))))
            pts = rng.random((n_is, n_pts)) * ray
            is_near = rng.random((n_is, n_pts)) < 0.5
            a_med = np.abs(rng.standard_normal(n_is))
            near_sorted = np.sort(np.where(is_near, pts, np.inf), axis=1)
            far_sorted = np.sort(np.where(~is_near, pts, np.inf), axis=1)
            n_near = np.sum(is_near, axis=1)
            n_far = n_pts - n_near
            row_i = np.arange(n_is)
            X_max = np.where(n_near > 0, near_sorted[row_i, np.maximum(n_near - 1, 0)], 0.0)
            Y_max = np.where(n_far > 0, far_sorted[row_i, np.maximum(n_far - 1, 0)], 0.0)

            def sum_sq_inc(s_mat, cnt):
                mask = np.arange(n_pts)[None, :] < cnt[:, None]
                clean = np.where(mask, s_mat, 0.0)
                prev = np.concatenate([np.zeros((n_is, 1)), clean[:, :-1]], axis=1)
                inc = np.where(mask, clean - prev, 0.0)
                return np.sum(inc * inc, axis=1), inc

            sq_n, inc_n = sum_sq_inc(near_sorted, n_near)
            sq_f, inc_f = sum_sq_inc(far_sorted, n_far)
            U_mult = np.where(a_med > np.abs(X_max - Y_max), np.exp(-0.5 * (sq_n + sq_f)), 0.0)
            M_tot = X_max + Y_max + a_med
            return U_mult, M_tot, near_sorted, n_near, inc_n, inc_f, a_med

        U1, M1, near1, nn1, inc1_n, inc1_f, amed1 = draw_group_list(l_g)
        U2, M2, near2, nn2, inc2_n, inc2_f, amed2 = draw_group_list(l_g)
        R_wt = U1 * U2
        u_prop = 2.0 * Z_s * (1.0 / np.maximum(rng.random(n_is), 1e-12) - 1.0)
        t_prop = u_prop / w_s

        def eval_V_group(near_s, n_n, M_tot, t_vec):
            mask = np.arange(l_g - 1)[None, :] < n_n[:, None]
            I_v = np.where(mask, near_s, 0.0)
            O_m_I = np.maximum(M_tot[:, None] - 2.0 * I_v, 0.0)
            step = np.minimum(t_vec[:, None], O_m_I)
            num = special.erfc((I_v + step) / math.sqrt(2.0 * s_var))
            den = special.erfc(I_v / math.sqrt(2.0 * s_var))
            return np.prod(np.where(mask, num / np.maximum(den, 1e-300), 1.0), axis=1)

        V1 = eval_V_group(near1, nn1, M1, t_prop)
        V2 = eval_V_group(near2, nn2, M2, t_prop)
        L_wt = (
            R_wt * V1 * V2
            * np.where((M1 > t_prop) & (M2 > t_prop), 1.0, 0.0)
            * np.exp(-0.5 * (t_prop**2) / s_var)
            * ((1.0 + u_prop / (2.0 * Z_s)) ** 2)
        )
        mean_L, mean_R = float(np.mean(L_wt)), float(np.mean(R_wt))
        q_ratio = mean_L / mean_R
        se_ratio = float(np.std(L_wt - q_ratio * R_wt, ddof=1) / (math.sqrt(n_is) * mean_R))
        ind_exp = (u_prop <= 2.0 * Z_s).astype(np.float64)
        p_exp = float(np.sum(L_wt * ind_exp) / np.sum(L_wt))
        se_exp = float(np.std(L_wt * (ind_exp - p_exp), ddof=1) / (math.sqrt(n_is) * mean_L))

        def draw_abs_sum(inc_n, inc_f, amed):
            sg_n = np.where(rng.random(inc_n.shape) < 0.5, 1.0, -1.0)
            sg_f = np.where(rng.random(inc_f.shape) < 0.5, 1.0, -1.0)
            sg_m = np.where(rng.random(n_is) < 0.5, 1.0, -1.0)
            return np.abs(np.sum(sg_n * inc_n, axis=1) + np.sum(sg_f * inc_f, axis=1) + sg_m * amed)

        A1 = draw_abs_sum(inc1_n, inc1_f, amed1)
        A2 = draw_abs_sum(inc2_n, inc2_f, amed2)
        ind_det = ((A1 > t_prop) & (A2 > t_prop)).astype(np.float64)
        d_mean = float(np.sum(L_wt * ind_det) / np.sum(L_wt))
        d_se = float(np.std(L_wt * (ind_det - d_mean), ddof=1) / (math.sqrt(n_is) * mean_L))
        sj_is[str(w_s)] = {
            "ratio": q_ratio, "ratio_se": se_ratio,
            "p_exp": p_exp, "p_exp_se": se_exp,
            "D_j": d_mean, "D_j_se": d_se,
            "ess": float((np.sum(L_wt) ** 2) / np.sum(L_wt**2)),
        }
        print(f"  S_j IS w={w_s:3d}: ratio={q_ratio:.4f}+/-{se_ratio:.4f}, "
              f"P(wt<=2Z)={p_exp:.4f}+/-{se_exp:.4f}, E[D_j]={d_mean:.5f}+/-{d_se:.5f}", flush=True)

    return {
        "transverse": trans,
        "perim_checked": perim_checked, "perim_violations": perim_violations,
        "p1_exact_matches": p1_exact_matches, "p1_total_checks": p1_total_checks,
        "p1_is": p1_table, "rho1_is": rho1_table,
        "sj_match": sj_match, "sj_total": sj_total, "sj_is": sj_is,
    }


# ---------------------------------------------------------------------------
# Part 6: Exact 31-Bit Rounded Conditional-Table FPGA Sampler Validation
# ---------------------------------------------------------------------------
def run_part6_fpga(rng: np.random.Generator, rates: dict) -> dict:
    print("=== Part 6: Exact 31-Bit Rounded Conditional-Table FPGA Sampler ===", flush=True)
    w = 3
    spins, vprod, sp_prod = build_spin_tables(w)
    r3 = rates["3"]["r_w"]
    fpga_out = {}
    SCALE31 = 1 << 31
    D_mat = (spins @ spins.T).astype(np.int32)

    for n, B, n_pairs in [(128, 128, 256), (256, 96, 256)]:
        t_sc = 1.5
        T = t_sc / ((n - 1) * r3)
        Jh = rng.standard_normal((B, n - 1, w))
        Jv = rng.standard_normal((B, n, w - 1))
        res = exact_gibbs_batch(Jh, Jv, T, spins, vprod, sp_prod, need_Y=False, return_tables=True)
        exact_xs = res["X_n"]
        p_last = res["p_last"]          # (B, 8)
        bwd_trans = res["bwd_trans"]    # (n-1, B, 8, 8)

        # Store exact rounded thresholds in uint32 ([0, 2^31] fits strictly inside 32-bit unsigned integers;
        # zero-extended 31-bit uniforms in [0, 2^31 - 1] share one word per replica per step across all 7 comparisons).
        thr_last = np.rint(np.cumsum(p_last, axis=1)[:, :-1] * SCALE31).astype(np.uint32)        # (B, 7)
        thr_bwd = np.rint(np.cumsum(bwd_trans, axis=3)[:, :, :, :-1] * SCALE31).astype(np.uint32)  # (n-1, B, 8, 7)
        assert int(np.max(thr_last)) <= SCALE31 and int(np.max(thr_bwd)) <= SCALE31

        samp_xs = np.empty(B, dtype=np.float64)
        for k in range(B):
            u1 = rng.integers(0, SCALE31, size=(n, n_pairs), dtype=np.uint32)
            u2 = rng.integers(0, SCALE31, size=(n, n_pairs), dtype=np.uint32)
            s1 = np.sum(u1[n - 1, :, None] >= thr_last[k, None, :], axis=1)
            s2 = np.sum(u2[n - 1, :, None] >= thr_last[k, None, :], axis=1)
            dot_acc = D_mat[s1, s2].astype(np.float64)
            for c in range(n - 2, -1, -1):
                s1 = np.sum(u1[c, :, None] >= thr_bwd[c, k, s1, :], axis=1)
                s2 = np.sum(u2[c, :, None] >= thr_bwd[c, k, s2, :], axis=1)
                dot_acc += D_mat[s1, s2]
            samp_xs[k] = float(np.mean((dot_acc / (n * w)) ** 2))
        assert np.all(np.isfinite(samp_xs))

        diff = samp_xs - exact_xs
        mean_diff = float(np.mean(diff))
        se_diff = float(np.std(diff, ddof=1) / math.sqrt(B))
        tv_bound = float(2.0 * n * (1 << w) / SCALE31)
        table_bytes = n * (1 << w) * ((1 << w) - 1) * 4
        fpga_out[str(n)] = {
            "n": n, "w": w, "t_sc": t_sc, "n_inst": B, "n_pairs": n_pairs,
            "exact_mean": float(np.mean(exact_xs)), "samp_mean": float(np.mean(samp_xs)),
            "paired_diff": mean_diff, "paired_se": se_diff,
            "tv_rounding_bound": tv_bound, "table_bytes": table_bytes,
            "exact_vals": exact_xs.tolist(), "samp_vals": samp_xs.tolist(),
        }
        print(f"  FPGA w=3 n={n}: exact={np.mean(exact_xs):.5f}, samp={np.mean(samp_xs):.5f}, "
              f"diff={mean_diff:+.5f}+/-{se_diff:.5f}, TV<={tv_bound:.2e}, RAM={table_bytes} B", flush=True)
        assert abs(mean_diff) < 3.5 * se_diff
    return fpga_out


# ---------------------------------------------------------------------------
# Publication Figures (6 Vector PDFs, Pure Black Text, Zero Overlaps)
# ---------------------------------------------------------------------------
def make_figures(p1: dict, p2: dict, p3: dict, p4: dict, p5: dict, p6: dict) -> None:
    print("=== Generating 6 Publication-Grade Vector PDF Figures ===", flush=True)

    # --- Fig 1: End-Twist CDF & Width Dependence of Stationary Rates ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    zs = np.array(p2["twist"]["1"]["zs"])
    ax1.plot(zs, 1.0 - np.exp(-zs), color="#000000", lw=1.6, ls="--", label=r"$\mathrm{Exp}(1)$ limit $1 - e^{-z}$")
    for wk, col, mk, lab in [("1", C_BLUE, "o", r"$w=1, n=128$"),
                             ("2", C_RED, "s", r"$w=2, n=128$"),
                             ("3", C_GREEN, "^", r"$w=3, n=96$")]:
        cdf = np.array(p2["twist"][wk]["cdf"])
        ax1.plot(zs[::5], cdf[::5], color=col, marker=mk, ms=4.5, lw=1.1, label=lab)
    ax1.set_xlabel(r"Scaled end-twist $z = L r_w D$")
    ax1.set_ylabel(r"Empirical CDF $\mathbb{P}(L r_w D \leq z)$")
    ax1.set_title(r"(a) Clamped end-twist convergence to $\mathrm{Exp}(1)$")
    ax1.set_xlim(0, 4.5); ax1.set_ylim(0, 1.03)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)

    ws = np.array([1, 2, 3, 4], dtype=np.float64)
    rw_v = np.array([p2["rates"][str(int(w))]["r_w"] for w in ws])
    rw_e = np.array([1.96 * p2["rates"][str(int(w))]["r_se"] for w in ws])
    bw_v = np.array([p2["rates"][str(int(w))]["b_w"] for w in ws])
    bw_e = np.array([1.96 * p2["rates"][str(int(w))]["b_se"] for w in ws])
    rat_v = np.array([p2["rates"][str(int(w))]["sqrt2pi_b_over_sqrtw_r"] for w in ws])
    rat_e = np.array([1.96 * p2["rates"][str(int(w))]["ratio_se"] for w in ws])

    ax2.errorbar(ws, rw_v, yerr=rw_e, fmt="o-", color=C_BLUE, capsize=3, lw=1.3, label=r"Thermal rate $r_w$")
    ax2.errorbar(ws, bw_v, yerr=bw_e, fmt="s-", color=C_RED, capsize=3, lw=1.3, label=r"Noise rate $b_w$")
    ax2.errorbar(ws, rat_v, yerr=rat_e, fmt="^-", color=C_GREEN, capsize=3, lw=1.3, label=r"$\sqrt{2\pi}\,b_w / (\sqrt{w}\,r_w)$")
    ax2.axhline(1.0, color="#000000", ls=":", lw=1.1, label=r"Straight-wall floor $1$")
    ax2.axhline(math.sqrt(2.0 / math.pi), color=C_GRAY, ls="--", lw=1.0, label=r"Prop. 1 bound $\sqrt{2/\pi}$")
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel(r"Strip width $w$")
    ax2.set_ylabel(r"Stationary rate / dimensionless ratio")
    ax2.set_title(r"(b) Stationary rates $r_w, b_w$ and wall-size ratio")
    ax2.set_xlim(0.7, 4.3); ax2.set_ylim(0.15, 1.38)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="center right", frameon=True, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_twist_and_rates.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: OU Bond-Rotation Overlap Chaos & 1/2-Stable Spectral Law ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    h_dense = np.linspace(0.0, 4.2, 200)
    ax1.plot(h_dense, F_profile(2.0 * h_dense), color="#000000", lw=1.6, ls="--", label=r"Limit $F(2h)$")
    for wk, col, mk, lab in [("1", C_BLUE, "o", r"$w=1, n=128$"),
                             ("2", C_RED, "s", r"$w=2, n=96$"),
                             ("3", C_GREEN, "^", r"$w=3, n=64$")]:
        d = p3["chaos"][wk]
        ax1.errorbar(d["hs"], d["r2_mean"], yerr=[1.96 * e for e in d["r2_se"]],
                     fmt=mk + "-", color=col, ms=4.8, capsize=3, lw=1.1, label=lab)
    ax1.set_xlabel(r"Scaled rotation angle $h = L b_w a$")
    ax1.set_ylabel(r"Mean-square overlap $\mathbb{E}[R_a^2]$")
    ax1.set_title(r"(a) Site-overlap crossover under bond rotation")
    ax1.set_xlim(0, 4.2); ax1.set_ylim(0, 1.04)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    s_dense = np.linspace(0.0, 9.0, 200)
    ax2.plot(s_dense, np.exp(-2.0 * 0.5 * np.sqrt(2.0 * s_dense)), color="#000000", lw=1.6, ls="--",
             label=r"$\exp(-2 d \sqrt{2s})$ ($d = 1/2$)")
    for wk, col, mk, lab in [("1", C_BLUE, "o", r"$w=1, n=128$"),
                             ("2", C_RED, "s", r"$w=2, n=96$"),
                             ("3", C_GREEN, "^", r"$w=3, n=64$")]:
        d = p3["spectral"][wk]
        ax2.errorbar(d["s_vals"], d["laplace_mean"], yerr=[1.96 * e for e in d["laplace_se"]],
                     fmt=mk + "-", color=col, ms=4.8, capsize=3, lw=1.1, label=lab)
    ax2.set_xlabel(r"Rescaled spectral parameter $s = -(n b_w)^2 \log(\cos a)$")
    ax2.set_ylabel(r"Two-point correlation $\mathbb{E}[f(J) f(J(a))]$")
    ax2.set_title(r"(b) $1/2$-stable Hermite degree Laplace transform")
    ax2.set_xlim(0, 8.8); ax2.set_ylim(-0.02, 1.04)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_chaos_and_spectral.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: Thermal Susceptibility / Terminal Response & Mixed Covariance ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    t_dense = np.linspace(0.0, 9.5, 200)
    ax1.plot(t_dense, F_profile(t_dense), color="#000000", lw=1.6, ls="--", label=r"Bulk limit $F(t)$")
    ax1.plot(t_dense, np.exp(-t_dense), color=C_GRAY, lw=1.4, ls=":", label=r"Terminal limit $e^{-t}$")
    t_tan = np.linspace(0.0, 1.4, 20)
    ax1.plot(t_tan, 1.0 - t_tan / 3.0, color=C_AMBER, lw=1.3, ls="-.", label=r"Initial slope $1 - t/3$")
    for wk, col, mk, lab in [("1", C_BLUE, "o", r"$w=1$"),
                             ("2", C_RED, "s", r"$w=2$"),
                             ("3", C_GREEN, "^", r"$w=3$")]:
        d = p4["thermal"][wk]
        ax1.errorbar(d["ts"], d["X_mean"], yerr=[1.96 * e for e in d["X_se"]],
                     fmt=mk, color=col, ms=4.5, capsize=2.5, label=r"$\mathbb{E}[X_n(T)]$, " + lab)
        if wk == "2":
            ax1.errorbar(d["ts"], d["Y_mean"], yerr=[1.96 * e for e in d["Y_se"]],
                         fmt="D", color=C_PURPLE, ms=4.2, capsize=2.5, label=r"$\mathbb{E}[Y(T)]$, $w=2$")
    ax1.set_xlabel(r"Scaled temperature $t = L r_w T$")
    ax1.set_ylabel(r"Normalized susceptibility / terminal response")
    ax1.set_title(r"(a) Bulk susceptibility $X_n(T)$ and terminal $Y(T)$")
    ax1.set_xlim(0, 9.4); ax1.set_ylim(-0.02, 1.04)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.5, ncol=2)

    mx = p4["mixed_w2"]
    cg = np.array(mx["c_grid"])
    ax2.plot(cg, mx["cross_pred"], color=C_BLUE, lw=1.5, ls="--", label=r"Poisson $F(K_2(\tau, c))$")
    ax2.errorbar(cg, mx["cross_mean"], yerr=[1.96 * e for e in mx["cross_se"]],
                 fmt="o", color=C_BLUE, ms=5, capsize=3, label=r"Measured $\mathbb{E}[X_n^\times(T,a)]$")
    ax2_r = ax2.twinx()
    ax2_r.plot(cg, mx["cov_pred"], color=C_RED, lw=1.5, ls=":", label=r"Poisson $C(t, \kappa)$")
    ax2_r.errorbar(cg, mx["cov_mean"], yerr=[1.96 * e for e in mx["cov_se"]],
                   fmt="s", color=C_RED, ms=4.8, capsize=3, label=r"Measured $\mathrm{Cov}(X_n, X_n^{(a)})$")
    ax2.set_xlabel(r"Scaled rotation $c = L a$ (at $w=2, n=96, L T = 3$)")
    ax2.set_ylabel(r"Cross-replica overlap $\mathbb{E}[X_n^\times(T,a)]$")
    ax2_r.set_ylabel(r"Disorder covariance $\mathrm{Cov}(X_n, X_n^{(a)})$")
    ax2.set_title(r"(b) Joint thermal-bond response and covariance")
    ax2.set_xlim(-0.2, 8.3); ax2.set_ylim(0.10, 0.72)
    ax2_r.set_ylim(-0.002, 0.052)
    ax2.grid(True, alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_thermal_and_covariance.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 4: Transverse Bulk Sensitivity & Short-Wall Exclusion ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for wk, col, mk, lab in [("2", C_BLUE, "o", "$w=2$ (rows 1\u20132)"),
                             ("3", C_RED, "s", "$w=3$ (rows 1\u20132)")]:
        tr = p5["transverse"][wk]
        ax1.errorbar(tr["ns"], tr["n_prob"], yerr=[1.96 * e for e in tr["n_se"]],
                     fmt=mk + "-", color=col, ms=5.5, capsize=3.5, lw=1.3, label=lab)
        ax1.axhline(tr["c_tau_pred"], color=col, ls="--", lw=1.2,
                    label=r"Bulk limit $c_\tau = " + f"{tr['c_tau_pred']:.2f}$ ($w={wk}$)")
    ax1.set_xlabel(r"Strip length $n$")
    ax1.set_ylabel(r"Rescaled sensitivity $n\,\mathbb{P}(\sigma_e^{++} \neq \sigma_e^{+-})$")
    ax1.set_title(r"(a) Transverse vertical-edge bulk sensitivity (Thm. 2)")
    ax1.set_xlim(18, 102); ax1.set_ylim(0.0, 2.15)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0, ncol=2)

    ws_sw = np.array([1, 2, 3, 4, 5, 6], dtype=np.float64)
    p_st = np.array([max(p2["short_wall"][str(int(w))]["p_straight"], 1e-4) for w in ws_sw])
    p_sc = np.array([max(p2["short_wall"][str(int(w))]["p_short_cond"], 1e-4) for w in ws_sw])
    ws_4 = np.array([1, 2, 3, 4], dtype=np.float64)
    st_zg = np.array([max(p2["rates"][str(int(w))]["straight_frac"], 1e-4) for w in ws_4])

    ax2.semilogy(ws_sw, p_st, "o-", color=C_BLUE, lw=1.3, ms=5, label=r"Uncond. $\mathbb{P}(M_D = w)$ ($n=10$)")
    ax2.semilogy(ws_sw, p_sc, "s-", color=C_RED, lw=1.3, ms=5, label=r"Small-twist $\mathbb{P}(M_D = w \mid D \leq q_{25})$ ($n=10$)")
    ax2.semilogy(ws_4, st_zg, "^--", color=C_GREEN, lw=1.3, ms=5.5, label=r"Zero-gap straight $\nu_w(w)/r_w$ ($n=64, w \leq 4$)")
    ax2.set_xticks([1, 2, 3, 4, 5, 6])
    ax2.set_xlabel(r"Strip width $w$")
    ax2.set_ylabel(r"Short-wall probability (log scale)")
    ax2.set_title(r"(b) Exponential exclusion of short walls (Thm. 6)")
    ax2.set_xlim(0.7, 6.3); ax2.set_ylim(2e-3, 1.4)
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower left", frameon=True, fontsize=7.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_transverse_and_shortwall.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 5: Radius-One Coalescence Cost & Exact One-Step S_j Law ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ws_r1 = [2, 4, 6, 8, 12, 16, 24, 32]
    p1_c = [p5["p1_is"][str(w)]["norm_cost"] for w in ws_r1]
    p1_e = [1.96 * p5["p1_is"][str(w)]["norm_se"] for w in ws_r1]
    r1_c = [p5["rho1_is"][str(w)]["norm_cost"] for w in ws_r1]
    r1_e = [1.96 * p5["rho1_is"][str(w)]["norm_se"] for w in ws_r1]

    ax1.errorbar(ws_r1, p1_c, yerr=p1_e, fmt="o-", color=C_BLUE, ms=5, capsize=3, lw=1.3,
                 label=r"$-\log p_1(w) / (w \log w)$")
    ax1.errorbar(ws_r1, r1_c, yerr=r1_e, fmt="s-", color=C_RED, ms=5, capsize=3, lw=1.3,
                 label=r"$-\log(1 - \rho_1(w)) / (w \log w)$")
    ax1.axhline(2.0, color=C_BLUE, ls="--", lw=1.1, label=r"Asymptotic slope $2$ (Thm. 10)")
    ax1.axhline(1.0, color=C_RED, ls=":", lw=1.2, label=r"Asymptotic slope $1$ (Thm. 10)")
    ax1.set_xlabel(r"Strip width $w$")
    ax1.set_ylabel(r"Normalized negative log probability")
    ax1.set_title(r"(a) Radius-1 coalescence and 1-step contraction cost")
    ax1.set_xlim(0, 34); ax1.set_ylim(0.1, 2.65)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8, ncol=2)

    ws_sj = [8, 16, 32, 64, 128, 256]
    rat_sj = [p5["sj_is"][str(w)]["ratio"] for w in ws_sj]
    rat_sje = [1.96 * p5["sj_is"][str(w)]["ratio_se"] for w in ws_sj]
    pe_sj = [p5["sj_is"][str(w)]["p_exp"] for w in ws_sj]
    pe_sje = [1.96 * p5["sj_is"][str(w)]["p_exp_se"] for w in ws_sj]
    dj_sj = [p5["sj_is"][str(w)]["D_j"] for w in ws_sj]
    dj_sje = [1.96 * p5["sj_is"][str(w)]["D_j_se"] for w in ws_sj]

    ax2.set_xscale("log", base=2)
    ax2.errorbar(ws_sj, rat_sj, yerr=rat_sje, fmt="o-", color=C_BLUE, ms=5, capsize=3, lw=1.2,
                 label=r"$\mathbb{P}(S_j) / [4 P_j P_{w-j} / (\pi w)]$")
    ax2.errorbar(ws_sj, dj_sj, yerr=dj_sje, fmt="^-", color=C_GREEN, ms=5, capsize=3, lw=1.2,
                 label=r"$\mathbb{E}[D_j \mid S_j]$")
    ax2.errorbar(ws_sj, pe_sj, yerr=pe_sje, fmt="s-", color=C_RED, ms=5, capsize=3, lw=1.2,
                 label=r"$\mathbb{P}(w t \leq 2 Z \mid S_j)$")
    ax2.axhline(1.0, color="#000000", ls="--", lw=1.0)
    ax2.axhline(1.0 - math.exp(-1.0), color=C_RED, ls=":", lw=1.1, label=r"$1 - e^{-1} \approx 0.6321$")
    ax2.set_xticks(ws_sj)
    ax2.set_xticklabels([str(w) for w in ws_sj])
    ax2.set_xlabel(r"Strip width $w$ ($s = 1/2$, $j = w/2$)")
    ax2.set_ylabel(r"Normalized ratio / conditional probability")
    ax2.set_title(r"(b) Exact 1-step single-product law (Prop. 2)")
    ax2.set_ylim(0.44, 1.58)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_coalescence_and_onestep.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 6: Exact Poisson Disorder Variance & FPGA 31-Bit Sampler ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ts_g = np.array(p1["ts_grid"])
    vg = np.array(p1["var_grid"])
    ax1.plot(ts_g, vg, color="#000000", lw=1.6, ls="--", label=r"Exact $\mathrm{Var}(\mathcal{X}_t) = C(t, 2t/3)$")
    for wk, col, mk, lab in [("1", C_BLUE, "o", r"$w=1, n=128$"),
                             ("2", C_RED, "s", r"$w=2, n=96$"),
                             ("3", C_GREEN, "^", r"$w=3, n=64$")]:
        d = p4["thermal"][wk]
        ax1.errorbar(d["ts"], d["X_var"], yerr=[1.96 * e for e in d["X_var_se"]],
                     fmt=mk, color=col, ms=4.8, capsize=3, label=lab)
    ax1.set_xlabel(r"Scaled temperature $t = L r_w T$")
    ax1.set_ylabel(r"Disorder variance $\mathrm{Var}(X_n(T))$")
    ax1.set_title(r"(a) Universal positive disorder variance (Thm. 1(iii))")
    ax1.set_xlim(0, 10.0); ax1.set_ylim(0.0, 0.056)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    f128 = p6["128"]
    f256 = p6["256"]
    ax2.plot([0.1, 1.0], [0.1, 1.0], color="#000000", ls="--", lw=1.3, label=r"Identity $y = x$")
    ax2.scatter(f128["exact_vals"], f128["samp_vals"], s=20, alpha=0.72, color=C_BLUE, marker="o",
                label=rf"$n=128$ ($\Delta = {f128['paired_diff']:+.4f} \pm {1.96*f128['paired_se']:.4f}$, $1.96\,\mathrm{{SE}}$)")
    ax2.scatter(f256["exact_vals"], f256["samp_vals"], s=22, alpha=0.78, color=C_RED, marker="^",
                label=rf"$n=256$ ($\Delta = {f256['paired_diff']:+.4f} \pm {1.96*f256['paired_se']:.4f}$, $1.96\,\mathrm{{SE}}$)")
    ax2.set_xlabel(r"Exact finite-strip $X_n(T)$ (transfer matrix)")
    ax2.set_ylabel(r"Software table sampler $\widehat{X}_n(T)$ (256 pairs)")
    ax2.set_title(r"(b) Software 31-bit-uniform sampler ($w=3, t=1.5$)")
    ax2.set_xlim(0.12, 1.02); ax2.set_ylim(0.12, 1.02)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, fontsize=7.1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_fpga_and_variance.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  All 6 vector PDFs saved to tex/figures/", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026122606)
    p1 = run_part1_arb()
    p2 = run_part2_rates_and_twist(rng)
    p3 = run_part3_chaos_and_spectral(rng, p2["rates"])
    p4 = run_part4_thermal_and_cov(rng, p2["rates"], p2["nu2_hist"])
    p5 = run_part5_transverse_and_boundary(rng, p2["rates"])
    p6 = run_part6_fpga(rng, p2["rates"])
    make_figures(p1, p2, p3, p4, p5, p6)

    summary = {
        "metadata": {
            "paper": "Weak Domain Walls, Disorder Chaos, and Spin-Glass Susceptibility in Gaussian Edwards-Anderson Strips",
            "repository": "https://github.com/yspennstate/edwards-anderson-strip-chaos",
            "math_brain_repo": "https://github.com/yspennstate/math-brain-public",
            "math_brain_paper": "https://doi.org/10.5281/zenodo.24156239",
            "brain_framework_repo": "https://github.com/yspennstate/brain-framework-public",
            "seed": 2026122606,
            "environment": {
                "python": f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "python_flint": getattr(flint, "__version__", "installed"),
                "matplotlib": matplotlib.__version__,
            },
        },
        "part1_arb": {k: v for k, v in p1.items() if k not in ("ts_grid", "var_grid")},
        "part2_rates": p2["rates"],
        "part2_twist": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("zs", "cdf")}
            for k, v in p2["twist"].items()
        },
        "part2_short_wall": p2["short_wall"],
        "part3_chaos": p3["chaos"],
        "part3_spectral": p3["spectral"],
        "part4_max_bf_err": p4["max_bf_err"],
        "part4_thermal": p4["thermal"],
        "part4_mixed_w2": p4["mixed_w2"],
        "part5_transverse": p5["transverse"],
        "part5_perim": {"checked": p5["perim_checked"], "violations": p5["perim_violations"]},
        "part5_p1_matches": {"matches": p5["p1_exact_matches"], "total": p5["p1_total_checks"]},
        "part5_p1_is": p5["p1_is"],
        "part5_rho1_is": p5["rho1_is"],
        "part5_sj_matches": {"matches": p5["sj_match"], "total": p5["sj_total"]},
        "part5_sj_is": p5["sj_is"],
        "part6_fpga": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("exact_vals", "samp_vals")}
            for k, v in p6.items()
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (DATA_DIR / "verification_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"=== ALL 6 PARTS PASSED in {summary['elapsed_sec']} s ===", flush=True)


if __name__ == "__main__":
    main()
