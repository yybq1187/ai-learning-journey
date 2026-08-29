"""阶段 F 使用的前馈网络与 Pre-LN Transformer Block。"""

from __future__ import annotations

import math

import tensorflow as tf

from tiny_tf_gpt.attention import CausalSelfAttention


def _validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} 必须是整数。")
    if value < 1:
        raise ValueError(f"{name} 必须为正。")


def _validate_rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} 必须是数值。")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise ValueError(f"{name} 必须位于 [0, 1)。")
    return result


@tf.keras.utils.register_keras_serializable(package="TinyTFGPT")
class FeedForwardNetwork(tf.keras.layers.Layer):
    """逐位置执行 ``Dense → exact GELU → Dense → Dropout``。"""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout_rate: float = 0.0,
        use_bias: bool = True,
        seed: int | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        _validate_positive_int("d_model", d_model)
        _validate_positive_int("d_ff", d_ff)
        if d_ff <= d_model:
            raise ValueError("d_ff 必须大于 d_model。")
        if not isinstance(use_bias, bool):
            raise TypeError("use_bias 必须是布尔值。")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TypeError("seed 必须是整数或 None。")
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = _validate_rate("dropout_rate", dropout_rate)
        self.use_bias = use_bias
        self.seed = seed
        self.expand = tf.keras.layers.Dense(d_ff, use_bias=use_bias, name="expand")
        self.contract = tf.keras.layers.Dense(d_model, use_bias=use_bias, name="contract")
        self.output_dropout = tf.keras.layers.Dropout(
            self.dropout_rate, seed=seed, name="output_dropout"
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        shape = tf.TensorShape(input_shape)
        if shape.rank != 3 or shape[-1] is None or int(shape[-1]) != self.d_model:
            raise ValueError(f"FFN input_shape 必须是 [B,T,{self.d_model}]。")
        if not self.expand.built:
            self.expand.build(shape)
        expanded = shape[:-1].concatenate(self.d_ff)
        if not self.contract.built:
            self.contract.build(expanded)
        super().build(shape)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        values = tf.convert_to_tensor(inputs)
        if not values.dtype.is_floating:
            raise TypeError("FFN inputs 必须是浮点张量。")
        if values.shape.rank != 3 or values.shape[-1] != self.d_model:
            raise ValueError(f"FFN inputs 必须是 [B,T,{self.d_model}]。")
        hidden = tf.nn.gelu(self.expand(values), approximate=False)
        output = self.contract(hidden)
        output = self.output_dropout(output, training=training)
        tf.debugging.assert_all_finite(output, "FFN output 包含 NaN 或 Infinity。")
        return output

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "d_ff": self.d_ff,
                "dropout_rate": self.dropout_rate,
                "use_bias": self.use_bias,
                "seed": self.seed,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable(package="TinyTFGPT")
class TransformerBlock(tf.keras.layers.Layer):
    """带两条残差连接的 Pre-LN decoder Transformer Block。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention_dropout_rate: float = 0.0,
        residual_dropout_rate: float = 0.0,
        layer_norm_epsilon: float = 1e-5,
        attention_use_bias: bool = False,
        ffn_use_bias: bool = True,
        seed: int | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        _validate_positive_int("d_model", d_model)
        _validate_positive_int("num_heads", num_heads)
        _validate_positive_int("d_ff", d_ff)
        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除。")
        if d_ff <= d_model:
            raise ValueError("d_ff 必须大于 d_model。")
        if not isinstance(layer_norm_epsilon, (int, float)) or isinstance(
            layer_norm_epsilon, bool
        ):
            raise TypeError("layer_norm_epsilon 必须是数值。")
        if not math.isfinite(float(layer_norm_epsilon)) or layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon 必须是有限正数。")
        if not isinstance(attention_use_bias, bool) or not isinstance(ffn_use_bias, bool):
            raise TypeError("bias 配置必须是布尔值。")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.attention_dropout_rate = _validate_rate(
            "attention_dropout_rate", attention_dropout_rate
        )
        self.residual_dropout_rate = _validate_rate(
            "residual_dropout_rate", residual_dropout_rate
        )
        self.layer_norm_epsilon = float(layer_norm_epsilon)
        self.attention_use_bias = attention_use_bias
        self.ffn_use_bias = ffn_use_bias
        self.seed = seed

        self.layer_norm_1 = tf.keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon, name="layer_norm_1"
        )
        self.attention = CausalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_rate=self.attention_dropout_rate,
            use_bias=attention_use_bias,
            seed=seed,
            name="causal_self_attention",
        )
        self.attention_output_dropout = tf.keras.layers.Dropout(
            self.residual_dropout_rate,
            seed=None if seed is None else seed + 1,
            name="attention_output_dropout",
        )
        self.layer_norm_2 = tf.keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon, name="layer_norm_2"
        )
        self.feed_forward = FeedForwardNetwork(
            d_model=d_model,
            d_ff=d_ff,
            dropout_rate=self.residual_dropout_rate,
            use_bias=ffn_use_bias,
            seed=None if seed is None else seed + 2,
            name="feed_forward",
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        """显式建立所有子层，使 Keras 可以可靠保存和恢复变量。"""

        shape = tf.TensorShape(input_shape)
        if shape.rank != 3 or shape[-1] is None or int(shape[-1]) != self.d_model:
            raise ValueError(f"TransformerBlock input_shape 必须是 [B,T,{self.d_model}]。")
        if not self.layer_norm_1.built:
            self.layer_norm_1.build(shape)
        if not self.attention.built:
            self.attention.build(shape)
        if not self.layer_norm_2.built:
            self.layer_norm_2.build(shape)
        if not self.feed_forward.built:
            self.feed_forward.build(shape)
        super().build(shape)

    def call(
        self,
        inputs: tf.Tensor,
        training: bool = False,
        return_attention_scores: bool = False,
    ) -> tf.Tensor | tuple[tf.Tensor, tf.Tensor]:
        values = tf.convert_to_tensor(inputs)
        if not values.dtype.is_floating:
            raise TypeError("TransformerBlock inputs 必须是浮点张量。")
        if values.shape.rank != 3 or values.shape[-1] != self.d_model:
            raise ValueError(f"TransformerBlock inputs 必须是 [B,T,{self.d_model}]。")
        normalized = self.layer_norm_1(values)
        attention_output, scores = self.attention(
            normalized, training=training, return_attention_scores=True
        )
        attention_output = self.attention_output_dropout(
            attention_output, training=training
        )
        residual = values + attention_output
        ffn_output = self.feed_forward(
            self.layer_norm_2(residual), training=training
        )
        output = residual + ffn_output
        tf.debugging.assert_all_finite(output, "TransformerBlock output 包含 NaN 或 Infinity。")
        if return_attention_scores:
            return output, scores
        return output

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "d_ff": self.d_ff,
                "attention_dropout_rate": self.attention_dropout_rate,
                "residual_dropout_rate": self.residual_dropout_rate,
                "layer_norm_epsilon": self.layer_norm_epsilon,
                "attention_use_bias": self.attention_use_bias,
                "ffn_use_bias": self.ffn_use_bias,
                "seed": self.seed,
            }
        )
        return config
