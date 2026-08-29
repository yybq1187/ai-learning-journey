from __future__ import annotations

import unittest

import tensorflow as tf

from tiny_tf_gpt.foundations.tensor_ops import (
    broadcast_add,
    dynamic_batch_row_sum,
    explain_broadcast_shapes,
    matrix_multiply,
    tensor_operations_report,
)


class TensorOperationsTests(unittest.TestCase):
    def test_report_tracks_scalar_vector_matrix_and_batch_ranks(self) -> None:
        report = tensor_operations_report()
        self.assertEqual(report["scalar"]["rank"], 0)
        self.assertEqual(report["vector"]["shape"], [3])
        self.assertEqual(report["matrix"]["shape"], [2, 3])
        self.assertEqual(report["batch"]["shape"], [2, 3, 4])

    def test_valid_broadcast_shape_and_values(self) -> None:
        result = broadcast_add(tf.ones([2, 3]), tf.constant([1.0, 2.0, 3.0]))
        self.assertEqual(result.shape.as_list(), [2, 3])
        self.assertEqual(result.numpy()[0].tolist(), [2.0, 3.0, 4.0])
        self.assertEqual(explain_broadcast_shapes([4, 1, 3], [1, 5, 3]), [4, 5, 3])

    def test_invalid_broadcast_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            broadcast_add(tf.ones([2, 3]), tf.ones([2]))
        with self.assertRaises(ValueError):
            explain_broadcast_shapes([2, 3], [4])

    def test_matrix_multiplication_shape_and_value(self) -> None:
        result = matrix_multiply(tf.constant([[1.0, 2.0]]), tf.constant([[3.0], [4.0]]))
        self.assertEqual(result.shape.as_list(), [1, 1])
        self.assertEqual(float(result.numpy()[0, 0]), 11.0)

    def test_illegal_matrix_shapes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            matrix_multiply(tf.ones([2, 3]), tf.ones([4, 2]))
        with self.assertRaises(ValueError):
            matrix_multiply(tf.ones([2, 3, 1]), tf.ones([1, 2]))

    def test_dynamic_batch_accepts_two_batch_sizes(self) -> None:
        sums_two, shape_two = dynamic_batch_row_sum(tf.ones([2, 3]))
        sums_five, shape_five = dynamic_batch_row_sum(tf.ones([5, 3]))
        self.assertEqual(shape_two.numpy().tolist(), [2, 3])
        self.assertEqual(shape_five.numpy().tolist(), [5, 3])
        self.assertEqual(sums_two.numpy().tolist(), [3.0, 3.0])
        self.assertEqual(len(sums_five), 5)


if __name__ == "__main__":
    unittest.main()
