# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F
from executorch.backends.cuda.triton.kernels.sdpa_key_ranges import (
    _check_head_offsets,
    sdpa_key_ranges,
)


def _windows(lengths, device="cuda"):
    """Key ranges and the equivalent dense mask of block-diagonal windows."""
    ranges = []
    start = 0
    for length in lengths:
        ranges += [(start, start + length)] * length
        start += length
    ranges = torch.tensor(ranges, dtype=torch.int32, device=device).view(-1, 2)
    keys = torch.arange(start, device=device)
    mask = (keys >= ranges[:, :1]) & (keys < ranges[:, 1:])
    return ranges, mask


def _reference(q, k, v, mask, scale):
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=mask, scale=scale
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SdpaKeyRangesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _qkv(self, length, heads=4, kv_heads=None, dim=96, dtype=torch.bfloat16):
        kv_heads = kv_heads or heads

        def make(h):
            return torch.randn(1, h, length, dim, device="cuda", dtype=dtype)

        return make(heads), make(kv_heads), make(kv_heads)

    def _check(self, q, k, v, ranges, mask, atol=2e-2):
        scale = q.shape[-1] ** -0.5
        out = sdpa_key_ranges(q, k, v, ranges, scale)
        self.assertEqual(out.shape, q.shape)
        self.assertEqual(out.dtype, q.dtype)
        torch.testing.assert_close(
            out.float(), _reference(q, k, v, mask, scale), atol=atol, rtol=0
        )
        return out

    def test_block_diagonal_windows(self):
        for lengths in (
            [1],
            [4],
            [5, 3],
            [1024, 1024, 64, 1024, 32],
            [17, 200, 1, 129, 64],
            # Two images' windows back to back.
            [1024, 512, 960, 1024, 96, 4],
        ):
            with self.subTest(lengths=lengths):
                ranges, mask = _windows(lengths)
                self._check(*self._qkv(sum(lengths)), ranges, mask)

    def test_head_dims_and_grouped_heads(self):
        ranges, mask = _windows([300, 77, 150])
        for dim, heads, kv_heads in (
            (8, 2, 2),
            (64, 4, 4),
            (80, 4, 2),
            (128, 8, 1),
            (256, 2, 2),
        ):
            with self.subTest(dim=dim, heads=heads, kv_heads=kv_heads):
                self._check(
                    *self._qkv(527, heads=heads, kv_heads=kv_heads, dim=dim),
                    ranges,
                    mask,
                )

    def test_float16(self):
        ranges, mask = _windows([100, 28])
        self._check(*self._qkv(128, dtype=torch.float16), ranges, mask, atol=5e-3)

    def test_without_ranges_every_row_sees_every_key(self):
        q, k, v = self._qkv(1100)
        out = self._check(q, k, v, None, None)
        full = torch.tensor([[0, 1100]], dtype=torch.int32, device="cuda")
        self.assertTrue(
            torch.equal(
                out,
                sdpa_key_ranges(q, k, v, full.expand(1100, 2).contiguous(), 96**-0.5),
            )
        )

    def test_overlapping_and_empty_ranges(self):
        length = 300
        lo = torch.randint(0, length, (length,), device="cuda")
        hi = lo + torch.randint(0, 200, (length,), device="cuda")
        hi[::7] = lo[::7]
        ranges = torch.stack([lo, hi], dim=1).to(torch.int32)
        keys = torch.arange(length, device="cuda")
        mask = (keys >= lo[:, None]) & (keys < hi[:, None])
        q, k, v = self._qkv(length)
        out = sdpa_key_ranges(q, k, v, ranges, 96**-0.5)
        empty = ~mask.any(dim=1)
        self.assertTrue(empty.any())
        self.assertTrue(
            torch.equal(out[:, :, empty], torch.zeros_like(out[:, :, empty]))
        )
        torch.testing.assert_close(
            out[:, :, ~empty].float(),
            _reference(q, k, v, mask, 96**-0.5)[:, :, ~empty],
            atol=2e-2,
            rtol=0,
        )

    def test_batches_strides_and_longer_keys(self):
        # Two batches in the [B, L, H, D] layout attention projections produce,
        # with more keys than queries.
        q, k, v = (
            torch.randn(
                2, length, 4, 80, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2)
            for length in (300, 500, 500)
        )
        lo = torch.randint(0, 400, (300,), device="cuda")
        ranges = torch.stack([lo, lo + 100], dim=1).to(torch.int32)
        keys = torch.arange(500, device="cuda")
        self._check(q, k, v, ranges, (keys >= lo[:, None]) & (keys < lo[:, None] + 100))
        self._check(q, k, v, None, None)

    def test_rejects_bad_ranges(self):
        q, k, v = self._qkv(16)
        ranges, _ = _windows([16])
        for bad in (
            ranges.long(),
            ranges[:8],
            ranges.t().contiguous().t(),
            ranges.cpu(),
        ):
            with self.assertRaises(ValueError):
                sdpa_key_ranges(q, k, v, bad, 1.0)

    def test_rejects_heads_past_32_bit_offsets(self):
        def rows(length):
            return torch.empty_strided(
                (1, 1, length, 128), (0, 0, 2**14, 1), device="meta"
            )

        _check_head_offsets(rows(2**17 - 1))
        with self.assertRaises(ValueError):
            _check_head_offsets(rows(2**17))


if __name__ == "__main__":
    unittest.main()
