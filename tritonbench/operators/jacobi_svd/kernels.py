# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Extracted from flagos-ai/FlagGems at 3f1f896fd90f5db42d167d64fcb9691326071bc2.
# src/flag_gems/ops/svd.py SHA-256 91910f8242ec6fe2ab2225a68bebc3af29c40f2deda82f4df1cf5d1f81ffd1e3.
# Removed the FlagGems libentry decorators and unrelated operators.
# See LICENSE.FlagGems in the repository root for the Apache 2.0 license.

import triton
import triton.language as tl


@triton.jit
def _small_jacobi_svd_kernel(
    A,
    A_WORK,
    V_WORK,
    U,
    S,
    V,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWEEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_K)
    row_mask = rows < ROWS
    col_mask = cols < K
    eps = 1.0e-20

    a_base = A + pid * M * N
    aw_base = A_WORK + pid * K * ROWS
    vw_base = V_WORK + pid * K * K

    for j in tl.static_range(0, K):
        if TALL:
            vals = tl.load(a_base + rows * N + j, mask=row_mask, other=0.0).to(
                tl.float32
            )
        else:
            vals = tl.load(a_base + j * N + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        tl.store(aw_base + j * ROWS + rows, vals, mask=row_mask)
        ident_col = tl.where(cols == j, 1.0, 0.0)
        tl.store(vw_base + j * K + cols, ident_col, mask=col_mask)

    for _ in tl.static_range(0, SWEEPS):
        for p in tl.static_range(0, K):
            for q in tl.static_range(p + 1, K):
                ap = tl.load(aw_base + p * ROWS + rows, mask=row_mask, other=0.0)
                aq = tl.load(aw_base + q * ROWS + rows, mask=row_mask, other=0.0)
                alpha = tl.sum(ap * ap)
                beta = tl.sum(aq * aq)
                gamma = tl.sum(ap * aq)
                abs_gamma = tl.abs(gamma)
                threshold = 1.0e-7 * tl.sqrt(alpha * beta + eps)
                active = abs_gamma > threshold

                safe_gamma = tl.where(active, gamma, 1.0)
                tau = (beta - alpha) / (2.0 * safe_gamma)
                sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                c = tl.rsqrt(1.0 + t * t)
                s_rot = t * c
                c = tl.where(active, c, 1.0)
                s_rot = tl.where(active, s_rot, 0.0)

                new_ap = c * ap - s_rot * aq
                new_aq = s_rot * ap + c * aq
                tl.store(aw_base + p * ROWS + rows, new_ap, mask=row_mask)
                tl.store(aw_base + q * ROWS + rows, new_aq, mask=row_mask)

                vp = tl.load(vw_base + p * K + cols, mask=col_mask, other=0.0)
                vq = tl.load(vw_base + q * K + cols, mask=col_mask, other=0.0)
                new_vp = c * vp - s_rot * vq
                new_vq = s_rot * vp + c * vq
                tl.store(vw_base + p * K + cols, new_vp, mask=col_mask)
                tl.store(vw_base + q * K + cols, new_vq, mask=col_mask)

    s_idx = tl.arange(0, BLOCK_K)
    s_vals = tl.full((BLOCK_K,), 0.0, dtype=tl.float32)
    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sqrt(tl.sum(col * col))
        s_vals = tl.where(s_idx == j, norm, s_vals)

    ranks = tl.zeros((BLOCK_K,), dtype=tl.int32)
    for i in tl.static_range(0, K):
        si = tl.sum(tl.where(s_idx == i, s_vals, 0.0))
        beats = ((si > s_vals) | ((si == s_vals) & (i < s_idx))) & (s_idx < K)
        ranks = ranks + beats.to(tl.int32)

    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sum(tl.where(s_idx == j, s_vals, 0.0))
        rank = tl.sum(tl.where(s_idx == j, ranks, 0))
        inv_norm = tl.where(norm > eps, 1.0 / norm, 0.0)
        tl.store(S + pid * K + rank, norm)

        basis = tl.load(vw_base + j * K + cols, mask=col_mask, other=0.0)
        if TALL:
            tl.store(U + pid * M * K + rows * K + rank, col * inv_norm, mask=row_mask)
            tl.store(V + pid * N * K + cols * K + rank, basis, mask=col_mask)
        else:
            tl.store(U + pid * M * K + cols * K + rank, basis, mask=col_mask)
            tl.store(V + pid * N * K + rows * K + rank, col * inv_norm, mask=row_mask)


@triton.jit
def _small_jacobi_svals_kernel(
    A,
    A_WORK,
    S,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    TALL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWEEPS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_R)
    s_idx = tl.arange(0, BLOCK_K)
    row_mask = rows < ROWS
    eps = 1.0e-20

    a_base = A + pid * M * N
    aw_base = A_WORK + pid * K * ROWS

    for j in tl.static_range(0, K):
        if TALL:
            vals = tl.load(a_base + rows * N + j, mask=row_mask, other=0.0).to(
                tl.float32
            )
        else:
            vals = tl.load(a_base + j * N + rows, mask=row_mask, other=0.0).to(
                tl.float32
            )
        tl.store(aw_base + j * ROWS + rows, vals, mask=row_mask)

    for _ in tl.static_range(0, SWEEPS):
        for p in tl.static_range(0, K):
            for q in tl.static_range(p + 1, K):
                ap = tl.load(aw_base + p * ROWS + rows, mask=row_mask, other=0.0)
                aq = tl.load(aw_base + q * ROWS + rows, mask=row_mask, other=0.0)
                alpha = tl.sum(ap * ap)
                beta = tl.sum(aq * aq)
                gamma = tl.sum(ap * aq)
                abs_gamma = tl.abs(gamma)
                threshold = 1.0e-7 * tl.sqrt(alpha * beta + eps)
                active = abs_gamma > threshold

                safe_gamma = tl.where(active, gamma, 1.0)
                tau = (beta - alpha) / (2.0 * safe_gamma)
                sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                t = sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                c = tl.rsqrt(1.0 + t * t)
                s_rot = t * c
                c = tl.where(active, c, 1.0)
                s_rot = tl.where(active, s_rot, 0.0)

                new_ap = c * ap - s_rot * aq
                new_aq = s_rot * ap + c * aq
                tl.store(aw_base + p * ROWS + rows, new_ap, mask=row_mask)
                tl.store(aw_base + q * ROWS + rows, new_aq, mask=row_mask)

    s_vals = tl.full((BLOCK_K,), 0.0, dtype=tl.float32)
    for j in tl.static_range(0, K):
        col = tl.load(aw_base + j * ROWS + rows, mask=row_mask, other=0.0)
        norm = tl.sqrt(tl.sum(col * col))
        s_vals = tl.where(s_idx == j, norm, s_vals)

    ranks = tl.zeros((BLOCK_K,), dtype=tl.int32)
    for i in tl.static_range(0, K):
        si = tl.sum(tl.where(s_idx == i, s_vals, 0.0))
        beats = ((si > s_vals) | ((si == s_vals) & (i < s_idx))) & (s_idx < K)
        ranks = ranks + beats.to(tl.int32)

    for j in tl.static_range(0, K):
        norm = tl.sum(tl.where(s_idx == j, s_vals, 0.0))
        rank = tl.sum(tl.where(s_idx == j, ranks, 0))
        tl.store(S + pid * K + rank, norm)
