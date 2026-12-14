# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bidirectional SDPA where each query row attends a contiguous range of keys.

``key_ranges[row] = (lo, hi)`` lets query row ``row`` see keys ``[lo, hi)``;
without ``key_ranges`` every row sees every key. A query tile visits only the
key tiles its rows' ranges reach, so block-diagonal attention over windows
(each row's range is its window) costs the sum of the windows' squares rather
than the square of the sequence, and needs no dense mask.

Any head dimension up to 256 works: tiles pad it to a power of two.
"""

from typing import Optional

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _sdpa_key_ranges_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    ranges_ptr,
    H,
    LQ,
    LK,
    HEAD_DIM,
    stride_qb,
    stride_qh,
    stride_ql,
    stride_kb,
    stride_kh,
    stride_kl,
    stride_vb,
    stride_vh,
    stride_vl,
    stride_ob,
    stride_oh,
    stride_ol,
    scale,
    NUM_GROUPS: tl.constexpr,
    HAS_RANGES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    # Batch and head offsets can pass 2**31 elements; offsets within a head
    # cannot (checked on the host).
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // H
    h = pid_bh % H
    h_kv = h // NUM_GROUPS

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_valid = rows < LQ
    offs_d = tl.arange(0, BLOCK_D)
    d_valid = offs_d < HEAD_DIM

    q_base = q_ptr + b * stride_qb + h * stride_qh
    q = tl.load(
        q_base + rows[:, None] * stride_ql + offs_d[None, :],
        mask=row_valid[:, None] & d_valid[None, :],
        other=0.0,
    )
    k_base = k_ptr + b * stride_kb + h_kv * stride_kh
    v_base = v_ptr + b * stride_vb + h_kv * stride_vh

    if HAS_RANGES:
        lo = tl.load(ranges_ptr + rows * 2, mask=row_valid, other=LK)
        hi = tl.load(ranges_ptr + rows * 2 + 1, mask=row_valid, other=0)
        lo = tl.maximum(lo, 0)
        hi = tl.minimum(hi, LK)
        start = (tl.min(lo, 0) // BLOCK_N) * BLOCK_N
        end = tl.max(hi, 0)
    else:
        start = 0
        end = LK

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    qk_scale = scale * 1.4426950408889634

    for start_n in tl.range(start, end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        col_valid = offs_n < end
        k = tl.load(
            k_base + offs_n[:, None] * stride_kl + offs_d[None, :],
            mask=col_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        if HAS_RANGES:
            visible = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] < hi[:, None])
        else:
            visible = col_valid[None, :]
        qk = tl.where(visible, qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        # A row that sees nothing yet keeps m = -inf; subtract 0 instead.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.math.exp2(qk - m_safe[:, None])
        alpha = tl.math.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            v_base + offs_n[:, None] * stride_vl + offs_d[None, :],
            mask=col_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new

    out = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    o_base = o_ptr + b * stride_ob + h * stride_oh
    tl.store(
        o_base + rows[:, None] * stride_ol + offs_d[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=row_valid[:, None] & d_valid[None, :],
    )


@triton_op("triton::sdpa_key_ranges", mutates_args={})
def sdpa_key_ranges(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_ranges: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Attend each query row to keys ``[lo, hi)`` of its ``key_ranges`` row.

    Args:
        query: ``[B, H_q, L_q, D]`` bfloat16 or float16.
        key, value: ``[B, H_kv, L_k, D]``, same dtype; ``H_q`` a multiple of
            ``H_kv``. The head dimension must be contiguous in all three.
        key_ranges: ``Int32[L_q, 2]`` on the query's device, ``(lo, hi)`` per
            query row, shared by every batch and head; clipped to ``[0, L_k]``.
            A row with ``lo >= hi`` sees no key and returns zeros. ``None``:
            every row sees every key.
        scale: softmax scale.
    Returns:
        ``[B, H_q, L_q, D]`` in the query's dtype, contiguous.
    """
    if query.dim() != 4 or key.shape != value.shape or key.dim() != 4:
        raise ValueError("query, key and value must be [B, H, L, D]")
    B, H, LQ, D = query.shape
    if key.shape[0] != B or key.shape[3] != D or H % key.shape[1] != 0:
        raise ValueError("key and value must match the query's batch and head size")
    if query.dtype not in (torch.bfloat16, torch.float16) or key.dtype != query.dtype:
        raise ValueError("query, key and value must share a bfloat16 or float16 dtype")
    if D > 256 or any(t.stride(3) != 1 for t in (query, key, value)):
        raise ValueError("the head dimension must be contiguous and at most 256")
    if key_ranges is not None and (
        key_ranges.dtype != torch.int32
        or key_ranges.shape != (LQ, 2)
        or not key_ranges.is_contiguous()
        or key_ranges.device != query.device
    ):
        raise ValueError(
            "key_ranges must be a contiguous Int32[L_q, 2] on the query's device"
        )
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    _check_head_offsets(query, key, value, out)
    # Two stages of these tiles fit the shared memory of every CUDA GPU from
    # sm80 on: at most 96 KiB, or 160 KiB of sm90's 227 KiB. A third stage
    # would not fit sm86, sm89 or sm120.
    BLOCK_D = max(16, triton.next_power_of_2(D))
    BLOCK_M = 128 if BLOCK_D <= 128 else 64
    BLOCK_N = 128 if BLOCK_D <= 128 else 32
    wrap_triton(_sdpa_key_ranges_kernel)[(triton.cdiv(LQ, BLOCK_M), B * H)](
        query,
        key,
        value,
        out,
        key_ranges if key_ranges is not None else 0,
        H,
        LQ,
        key.shape[2],
        D,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        scale,
        NUM_GROUPS=H // key.shape[1],
        HAS_RANGES=key_ranges is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=8 if BLOCK_D <= 128 else 4,
        num_stages=2,
    )
    return out


def _check_head_offsets(*tensors: torch.Tensor) -> None:
    if any(t.shape[2] * t.stride(2) >= 2**31 for t in tensors):
        raise ValueError("a head's rows must span fewer than 2**31 elements")


@sdpa_key_ranges.register_fake
def _sdpa_key_ranges_fake(query, key, value, key_ranges, scale):
    return torch.empty_like(query, memory_format=torch.contiguous_format)
