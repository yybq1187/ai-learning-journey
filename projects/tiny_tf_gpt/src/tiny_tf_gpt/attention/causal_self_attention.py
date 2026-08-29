"""手写缩放点积因果多头自注意力。

这一层只负责注意力本身。它没有位置编码、残差连接、LayerNorm 或前馈网络，
因此不能单独称为 Transformer Block，更不能称为 GPT。实现保留显式的
Q/K/V 投影、拆头、因果遮挡和拼头步骤，便于逐项检查公式和张量形状。
"""

from __future__ import annotations

import math

import tensorflow as tf


def build_causal_mask(sequence_length: int | tf.Tensor) -> tf.Tensor:
    """返回形状 ``[1, 1, T, T]`` 的下三角布尔 mask。

    第三个维度表示 query 位置，第四个维度表示 key 位置。只有
    ``key_position <= query_position`` 的位置可见。
    """

    if isinstance(sequence_length, bool):
        raise TypeError("sequence_length 不能是布尔值。")
    length = tf.convert_to_tensor(sequence_length)
    if not length.dtype.is_integer:
        raise TypeError("sequence_length 必须是整数。")
    tf.debugging.assert_rank(length, 0, message="sequence_length 必须是标量。")
    tf.debugging.assert_positive(length, message="sequence_length 必须为正。")
    positions = tf.range(length)
    query_positions = positions[:, tf.newaxis]
    key_positions = positions[tf.newaxis, :]
    return (key_positions <= query_positions)[tf.newaxis, tf.newaxis, :, :]


@tf.keras.utils.register_keras_serializable(package="TinyTFGPT")
class CausalSelfAttention(tf.keras.layers.Layer):
    """使用当前及历史位置计算多头自注意力的 Keras 层。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        use_bias: bool = False,
        seed: int | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        for name, value in (("d_model", d_model), ("num_heads", num_heads)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} 必须是整数。")
            if value < 1:
                raise ValueError(f"{name} 必须为正。")
        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除。")
        if isinstance(dropout_rate, bool) or not isinstance(dropout_rate, (int, float)):
            raise TypeError("dropout_rate 必须是数值。")
        dropout_rate = float(dropout_rate)
        if not math.isfinite(dropout_rate) or not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate 必须位于 [0, 1)。")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TypeError("seed 必须是整数或 None。")
        if not isinstance(use_bias, bool):
            raise TypeError("use_bias 必须是布尔值。")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_rate = dropout_rate
        self.use_bias = use_bias
        self.seed = seed

        # 四个 Dense 分别对应 W_Q、W_K、W_V 和 W_O。主实验关闭 bias，
        # 因而参数量可以直接写成 4 * d_model^2。
        self.query_projection = tf.keras.layers.Dense(
            d_model, use_bias=use_bias, name="query_projection"
        )
        self.key_projection = tf.keras.layers.Dense(
            d_model, use_bias=use_bias, name="key_projection"
        )
        self.value_projection = tf.keras.layers.Dense(
            d_model, use_bias=use_bias, name="value_projection"
        )
        self.output_projection = tf.keras.layers.Dense(
            d_model, use_bias=use_bias, name="output_projection"
        )
        self.attention_dropout = tf.keras.layers.Dropout(
            dropout_rate, seed=seed, name="attention_dropout"
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        """显式建立四个 Dense，保证 Keras 序列化/克隆没有未构建警告。"""

        shape = tf.TensorShape(input_shape)
        if shape.rank != 3:
            raise ValueError("attention input_shape 必须是 [B, T, C]。")
        if shape[-1] is None or int(shape[-1]) != self.d_model:
            raise ValueError(
                f"attention input_shape 最后一维必须等于 d_model={self.d_model}。"
            )
        for projection in (
            self.query_projection,
            self.key_projection,
            self.value_projection,
            self.output_projection,
        ):
            projection.build(shape)
        super().build(shape)

    def _validate_inputs(self, inputs: tf.Tensor) -> tf.Tensor:
        """检查输入 rank、特征维度、序列长度和有限性。"""

        values = tf.convert_to_tensor(inputs)
        if not values.dtype.is_floating:
            raise TypeError("attention inputs 必须是浮点张量。")
        if values.shape.rank is None:
            raise ValueError("attention inputs 的 rank 必须已知。")
        if values.shape.rank != 3:
            raise ValueError("attention inputs 必须是 [B, T, C] 三维张量。")
        if values.shape[-1] is None:
            raise ValueError("attention inputs 的最后一维必须已知。")
        if int(values.shape[-1]) != self.d_model:
            raise ValueError(
                f"attention inputs 最后一维必须等于 d_model={self.d_model}。"
            )
        tf.debugging.assert_positive(
            tf.shape(values)[0], message="attention batch 不能为空。"
        )
        tf.debugging.assert_positive(
            tf.shape(values)[1], message="attention sequence 不能为空。"
        )
        tf.debugging.assert_all_finite(values, "attention inputs 包含 NaN 或 Infinity。")
        return values

    def _split_heads(self, values: tf.Tensor) -> tf.Tensor:
        """把 ``[B,T,C]`` 改为 ``[B,H,T,D]``。"""

        shape = tf.shape(values)
        reshaped = tf.reshape(
            values,
            [shape[0], shape[1], self.num_heads, self.head_dim],
        )
        return tf.transpose(reshaped, [0, 2, 1, 3])

    def _merge_heads(self, values: tf.Tensor) -> tf.Tensor:
        """把 ``[B,H,T,D]`` 拼回 ``[B,T,C]``。"""

        transposed = tf.transpose(values, [0, 2, 1, 3])
        shape = tf.shape(transposed)
        return tf.reshape(transposed, [shape[0], shape[1], self.d_model])

    def call(
        self,
        inputs: tf.Tensor,
        training: bool = False,
        return_attention_scores: bool = False,
    ) -> tf.Tensor | tuple[tf.Tensor, tf.Tensor]:
        """执行缩放点积因果多头自注意力。"""

        values = self._validate_inputs(inputs)
        query = self._split_heads(self.query_projection(values))
        key = self._split_heads(self.key_projection(values))
        value = self._split_heads(self.value_projection(values))

        # [B,H,T,D] @ [B,H,D,T] -> [B,H,T,T]
        raw_scores = tf.matmul(query, key, transpose_b=True)
        scaled_scores = raw_scores / tf.cast(math.sqrt(self.head_dim), raw_scores.dtype)
        causal_mask = build_causal_mask(tf.shape(values)[1])
        masked_scores = tf.where(
            causal_mask,
            scaled_scores,
            tf.cast(-1e9, scaled_scores.dtype),
        )
        attention_scores = tf.nn.softmax(masked_scores, axis=-1)

        # 返回的 scores 保留 dropout 前概率，以便检查每行和为 1；真正用于
        # context 的权重在训练模式下才经过 dropout。
        dropped_scores = self.attention_dropout(attention_scores, training=training)
        context = tf.matmul(dropped_scores, value)
        output = self.output_projection(self._merge_heads(context))
        tf.debugging.assert_all_finite(output, "attention output 包含 NaN 或 Infinity。")
        if return_attention_scores:
            return output, attention_scores
        return output

    def get_config(self) -> dict[str, object]:
        """返回 Keras 序列化所需配置。"""

        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "dropout_rate": self.dropout_rate,
                "use_bias": self.use_bias,
                "seed": self.seed,
            }
        )
        return config
