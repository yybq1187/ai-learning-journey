"""字符级 Bigram 语言模型。

模型只有一个 `V×V` 转移 logits 表。输入位置上的字符 ID 选择表中的一行，
这一行直接作为该位置“下一个字符”的未归一化分数。它没有注意力、位置编码
或长程状态，因此特别适合检查语言模型最小训练闭环。
"""

from __future__ import annotations

import tensorflow as tf


class BigramLanguageModel(tf.keras.Model):
    """用当前字符预测下一个字符的最小 Keras 模型。"""

    def __init__(self, vocabulary_size: int, *, zero_initialize: bool = True) -> None:
        super().__init__(name="character_bigram")
        if not isinstance(vocabulary_size, int) or isinstance(vocabulary_size, bool):
            raise TypeError("vocabulary_size 必须是整数。")
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size 必须至少为 2。")
        self.vocabulary_size = vocabulary_size
        initializer: str | tf.keras.initializers.Initializer = (
            "zeros" if zero_initialize else tf.keras.initializers.GlorotUniform()
        )
        # output_dim 等于词表大小，所以每个字符对应一整行下一字符 logits，
        # 而不是通常用于语义表示的低维 embedding。
        self.transition_logits = tf.keras.layers.Embedding(
            input_dim=vocabulary_size,
            output_dim=vocabulary_size,
            embeddings_initializer=initializer,
            name="transition_logits",
        )

    def call(self, input_ids: tf.Tensor, training: bool = False) -> tf.Tensor:
        """返回形状 `[batch, time, vocabulary]` 的 logits。"""

        del training  # 模型没有 dropout 等训练/推理差异，保留参数以兼容 Keras。
        input_ids = tf.convert_to_tensor(input_ids)
        if not input_ids.dtype.is_integer:
            raise TypeError("input_ids 必须是整数张量。")
        tf.debugging.assert_rank_at_least(input_ids, 1, message="input_ids 至少需要一维。")
        tf.debugging.assert_greater_equal(input_ids, 0, message="token ID 不能为负。")
        tf.debugging.assert_less(
            input_ids,
            self.vocabulary_size,
            message="token ID 超出字符词表范围。",
        )
        return self.transition_logits(input_ids)

    def next_token_logits(self, current_token_ids: tf.Tensor) -> tf.Tensor:
        """对一批当前字符返回 `[batch, vocabulary]` 的下一字符 logits。"""

        values = tf.convert_to_tensor(current_token_ids)
        if values.shape.rank == 0:
            values = values[tf.newaxis]
        logits = self(values, training=False)
        return tf.reshape(logits, [-1, self.vocabulary_size])

    @property
    def expected_parameter_count(self) -> int:
        """Bigram 转移表的理论参数量。"""

        return self.vocabulary_size * self.vocabulary_size
