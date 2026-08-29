"""阶段 C 下一字符窗口和 tf.data 流水线测试。"""

from __future__ import annotations

import unittest

import numpy as np

from tiny_tf_gpt.data.dataset import (
    WindowedArrays,
    assert_shifted_targets,
    build_language_model_windows,
    make_language_model_dataset,
    window_count,
)


class WindowTests(unittest.TestCase):
    def test_window_count(self) -> None:
        self.assertEqual(window_count(10, context_length=4, stride=2), 3)
        self.assertEqual(window_count(4, context_length=4, stride=2), 0)

    def test_inputs_and_targets_are_shifted(self) -> None:
        windows = build_language_model_windows(range(10), context_length=4, stride=2)
        np.testing.assert_array_equal(windows.inputs[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(windows.targets[0], [1, 2, 3, 4])
        np.testing.assert_array_equal(windows.start_offsets, [0, 2, 4])
        assert_shifted_targets(windows.inputs, windows.targets)

    def test_short_split_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "太短"):
            build_language_model_windows([1, 2, 3], context_length=4, stride=1)

    def test_invalid_shift_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "右移"):
            assert_shifted_targets(np.array([[1, 2, 3]]), np.array([[4, 5, 6]]))

    def test_dataset_batch_shape_and_last_batch(self) -> None:
        windows = build_language_model_windows(range(18), context_length=4, stride=1)
        dataset = make_language_model_dataset(
            windows,
            batch_size=8,
            seed=7,
            shuffle=False,
            shuffle_buffer_size=10,
            drop_remainder=False,
            reshuffle_each_iteration=False,
        )
        shapes = [(x.shape.as_list(), y.shape.as_list()) for x, y in dataset]
        self.assertEqual(shapes, [([8, 4], [8, 4]), ([6, 4], [6, 4])])

    def test_same_seed_produces_same_order(self) -> None:
        windows = build_language_model_windows(range(40), context_length=4, stride=1)

        def order() -> list[int]:
            dataset = make_language_model_dataset(
                windows,
                batch_size=5,
                seed=42,
                shuffle=True,
                shuffle_buffer_size=100,
                drop_remainder=False,
                reshuffle_each_iteration=False,
            )
            return [int(row[0]) for x, _ in dataset for row in x.numpy()]

        self.assertEqual(order(), order())

    def test_bad_array_shapes_are_rejected(self) -> None:
        bad = WindowedArrays(np.array([1, 2]), np.array([1, 2]), np.array([0]))
        with self.assertRaisesRegex(ValueError, "二维"):
            make_language_model_dataset(
                bad,
                batch_size=2,
                seed=1,
                shuffle=False,
                shuffle_buffer_size=2,
                drop_remainder=False,
                reshuffle_each_iteration=False,
            )


if __name__ == "__main__":
    unittest.main()
