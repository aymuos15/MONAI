# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from monai.data import MetaTensor, list_data_collate
from monai.metrics.panoptic_quality import _bounded_remapped_iou, compute_panoptic_quality


class TestPanopticHistogram(unittest.TestCase):
    @parameterized.expand([(False, False), (True, False), (False, True), (True, True)])
    def test_background_marginals_and_sorted_metadata(self, pred_meta, gt_meta):
        p = torch.tensor([[3, 3, 0], [7, 7, 0]], dtype=torch.int32)
        g = torch.tensor([[0, 2, 2], [9, 9, 0]], dtype=torch.int32)
        if pred_meta:
            p = MetaTensor(p, meta={"marker": "pred"})
        if gt_meta:
            g = MetaTensor(g, meta={"marker": "gt"})
        actual = _bounded_remapped_iou(p, g)
        self.assertIs(type(actual), torch.Tensor)
        torch.testing.assert_close(actual, torch.tensor([[1 / 3, 0.0], [0.0, 1.0]]), rtol=0, atol=0)
        torch.testing.assert_close(
            compute_panoptic_quality(p, g, output_confusion_matrix=True),
            torch.tensor([1.0, 1.0, 1.0, 1.0]),
            rtol=0,
            atol=0,
        )
        if pred_meta:
            self.assertEqual(p.meta["marker"], "pred")
        if gt_meta:
            self.assertEqual(g.meta["marker"], "gt")

    @parameterized.expand([(-1,), (16,), (2**31 - 1,)])
    def test_declines_unbounded_labels_without_histogram(self, label):
        g = torch.tensor([[15, 0]], dtype=torch.int32)
        p = torch.tensor([[label, 0]], dtype=torch.int32)
        with patch("torch.bincount", side_effect=AssertionError("unexpected histogram")):
            self.assertIsNone(_bounded_remapped_iou(p, g))

    def test_collated_and_low_precision_fallback(self):
        x = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
        batch = list_data_collate([MetaTensor(x, meta={"idx": i}) for i in range(2)])
        self.assertIsNone(_bounded_remapped_iou(batch, batch))
        original = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            self.assertIsNone(_bounded_remapped_iou(x, x))
        finally:
            torch.set_default_dtype(original)

    def test_unremapped_dense_path_skips_histogram(self):
        p = torch.tensor([[1, 2]], dtype=torch.int32)
        g = torch.tensor([[1, 0]], dtype=torch.int32)
        with patch(
            "monai.metrics.panoptic_quality._bounded_remapped_iou", side_effect=AssertionError("unexpected fast path")
        ):
            actual = compute_panoptic_quality(p, g, remap=False, output_confusion_matrix=True)
        torch.testing.assert_close(actual, torch.tensor([1.0, 1.0, 0.0, 1.0]), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_declines_before_scalar_reads(self):
        x = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        with patch("torch.aminmax", side_effect=AssertionError("unexpected device reduction")):
            self.assertIsNone(_bounded_remapped_iou(x, x))
