# ********************************************************************************
# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao
# ********************************************************************************

import torch
from unittest import TestCase

from sonicmoe.functional.forward import _topk_fwd


class TestTopK(TestCase):
    def _call(self, x: torch.Tensor, k: int, is_softmax_over_topk: bool, norm_topk_probs: bool = False):
        values = torch.empty((x.size(0), k), dtype=torch.float32, device=x.device)
        indices = torch.empty((x.size(0), k), dtype=torch.int32, device=x.device)
        _topk_fwd(x, k, values, indices, is_softmax_over_topk, norm_topk_probs)
        return values, indices

    def _check_edge_rows(self, x: torch.Tensor, k: int, is_softmax_over_topk: bool):
        values, indices = self._call(x, k, is_softmax_over_topk)

        assert ((indices >= 0) & (indices < x.size(1))).all()
        for row in range(x.size(0)):
            assert indices[row].unique().numel() == k, f"duplicate indices: {indices[row].tolist()}"

        if is_softmax_over_topk:
            ref = torch.softmax(torch.topk(x, k, dim=-1).values.float(), dim=-1)
        else:
            ref = torch.topk(torch.softmax(x.float(), dim=-1), k, dim=-1).values

        assert torch.equal(torch.isnan(values), torch.isnan(ref))
        torch.testing.assert_close(values, ref, atol=1.5e-3, rtol=1.5e-3, equal_nan=True)

    def test_topk_nan_and_inf(self):
        x = torch.arange(64.0, device="cuda").repeat(4, 1)
        x[0, 13] = float("nan")
        x[1, 5] = float("inf")
        x[2, :] = float("-inf")

        for is_softmax_over_topk in (True, False):
            with self.subTest(is_softmax_over_topk=is_softmax_over_topk):
                self._check_edge_rows(x, 4, is_softmax_over_topk)

    def test_topk_nan_and_inf_multiwarp(self):
        x = torch.arange(512.0, device="cuda").repeat(3, 1)
        x[0, 7] = float("nan")
        x[1, 500] = float("inf")
        x[2, :] = float("-inf")

        for is_softmax_over_topk in (True, False):
            with self.subTest(is_softmax_over_topk=is_softmax_over_topk):
                self._check_edge_rows(x, 32, is_softmax_over_topk)
