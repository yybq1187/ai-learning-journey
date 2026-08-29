from __future__ import annotations

import unittest

import numpy as np

from tiny_tf_gpt.data.pipeline import (
    assert_disjoint_ids,
    build_dataset,
    collect_batch_ids,
    make_regression_split,
)


class DataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.split = make_regression_split(sample_count=20, test_stride=4)

    def _build(self, **overrides: object):
        values = {
            "ids": self.split.train_ids,
            "features": self.split.train_features,
            "labels": self.split.train_labels,
            "batch_size": 6,
            "seed": 11,
            "shuffle": True,
        }
        values.update(overrides)
        return build_dataset(**values)

    def test_train_and_test_ids_are_disjoint(self) -> None:
        self.assertFalse(set(self.split.train_ids) & set(self.split.test_ids))
        assert_disjoint_ids(self.split.train_ids, self.split.test_ids)

    def test_overlap_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "重叠"):
            assert_disjoint_ids([1, 2], [2, 3])

    def test_same_seed_has_same_shuffle_order(self) -> None:
        self.assertEqual(collect_batch_ids(self._build()), collect_batch_ids(self._build()))

    def test_different_seed_changes_shuffle_order(self) -> None:
        self.assertNotEqual(
            collect_batch_ids(self._build(seed=11)),
            collect_batch_ids(self._build(seed=12)),
        )

    def test_final_partial_batch_is_kept_by_default(self) -> None:
        batch_ids = collect_batch_ids(self._build(batch_size=6))
        self.assertEqual([len(batch) for batch in batch_ids], [6, 6, 3])

    def test_drop_remainder_removes_partial_batch(self) -> None:
        batch_ids = collect_batch_ids(self._build(batch_size=6, drop_remainder=True))
        self.assertEqual([len(batch) for batch in batch_ids], [6, 6])

    def test_map_scales_features_without_changing_labels(self) -> None:
        _, features, labels = next(iter(self._build(shuffle=False, feature_scale=2.0)))
        np.testing.assert_allclose(features.numpy(), self.split.train_features[:6] * 2.0)
        np.testing.assert_allclose(labels.numpy(), self.split.train_labels[:6])

    def test_empty_and_mismatched_data_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "空数据"):
            build_dataset(
                np.array([], dtype=np.int64),
                np.empty((0, 1), dtype=np.float32),
                np.empty((0, 1), dtype=np.float32),
                batch_size=1,
                seed=1,
                shuffle=False,
            )
        with self.assertRaisesRegex(ValueError, "样本数"):
            build_dataset(
                np.array([1, 2]),
                np.ones((1, 1), dtype=np.float32),
                np.ones((2, 1), dtype=np.float32),
                batch_size=1,
                seed=1,
                shuffle=False,
            )

    def test_invalid_batch_size_and_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._build(batch_size=0)
        with self.assertRaises(ValueError):
            build_dataset(
                np.array([[1, 2]]),
                np.ones((2, 1), dtype=np.float32),
                np.ones((2, 1), dtype=np.float32),
                batch_size=1,
                seed=1,
                shuffle=False,
            )


if __name__ == "__main__":
    unittest.main()
