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

import torch
from parameterized import parameterized

from monai.data import MetaTensor, list_data_collate
from monai.metrics.panoptic_quality import _get_pairwise_iou, compute_panoptic_quality


class _NoBincountTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.bincount:
            raise RuntimeError("bincount is unavailable in this tensor subclass")
        return super().__torch_function__(func, types, args, kwargs or {})


class TestPanopticQualityCompatibility(unittest.TestCase):
    def test_metadata_tensor_iou_is_plain_tensor(self):
        image = torch.tensor([[0, 1, 1], [2, 2, 0]])
        meta = MetaTensor(image, meta={"case": "overlapping instances"})
        for pred, gt in [(meta, meta), (image, meta), (meta, image)]:
            pairwise_iou, _, _ = _get_pairwise_iou(pred, gt)
            self.assertIs(type(pairwise_iou), torch.Tensor)
            torch.testing.assert_close(pairwise_iou, torch.eye(2, dtype=torch.float), rtol=0, atol=0)

    def test_collated_instance_ids(self):
        pair = [MetaTensor(torch.tensor([[1, 0], [0, 2]]), meta={"idx": i}) for i in range(2)]
        instances = list_data_collate(pair)
        self.assertTrue(instances.is_batch)
        actual = compute_panoptic_quality(instances, instances, output_confusion_matrix=True)
        torch.testing.assert_close(actual, torch.tensor([2.0, 0.0, 0.0, 2.0]))

    def test_half_default_preserves_scalar_division(self):
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            pred = torch.ones((2, 65536), dtype=torch.int)
            gt = pred.clone()
            gt[1] = 2
            matrix, _, _ = _get_pairwise_iou(pred, gt)
            overlap = torch.tensor(65536)
            scalar = (overlap / (2 * overlap)).float()
            torch.testing.assert_close(matrix, scalar.expand(2, 1), rtol=0, atol=0, equal_nan=True)
        finally:
            torch.set_default_dtype(original_dtype)

    def test_subclass_without_bincount_uses_per_mask_dispatch(self):
        image = torch.tensor([[0, 1, 1], [2, 2, 0]]).as_subclass(_NoBincountTensor)
        actual = compute_panoptic_quality(image, image, remap=False, output_confusion_matrix=True)
        self.assertIs(type(actual), torch.Tensor)
        torch.testing.assert_close(actual, torch.tensor([2, 0, 0, 2], dtype=torch.float), rtol=0, atol=0)

    @parameterized.expand(
        [
            ("negative_true", [[0, -1, 2]], [[0, 1, 2]], [1, 1, 1, 1]),
            ("negative_pred", [[0, 1, 2]], [[0, -1, 2]], [1, 1, 1, 1]),
            ("negative_only", [[-1, -1, 0]], [[1, 1, 0]], [0, 1, 1, 0]),
            ("no_background", [[1, 2, -1]], [[-1, 2, 1]], [0, 3, 3, 0]),
        ]
    )
    def test_negative_id_preserves_legacy_behavior(self, _, gt, pred, expected):
        actual = compute_panoptic_quality(
            torch.tensor(pred), torch.tensor(gt), remap=False, output_confusion_matrix=True
        )
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float), rtol=0, atol=0)

    def test_signed_id_preserves_legacy_index_error(self):
        pred, gt = torch.tensor([[0, -7, 1]]), torch.tensor([[0, 1, 1]])
        with self.assertRaises(IndexError):
            compute_panoptic_quality(pred, gt, remap=False, output_confusion_matrix=True)


if __name__ == "__main__":
    unittest.main()
