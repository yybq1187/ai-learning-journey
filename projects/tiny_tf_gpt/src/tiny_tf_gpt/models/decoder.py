"""字符级 decoder-only GPT 前向模型。"""

from __future__ import annotations

import math

import tensorflow as tf

from tiny_tf_gpt.models.transformer import TransformerBlock, _validate_positive_int


@tf.keras.utils.register_keras_serializable(package="TinyTFGPT")
class CharacterDecoderOnlyGPT(tf.keras.Model):
    """使用可学习绝对位置表示的 Pre-LN 字符级 decoder-only 模型。"""

    def __init__(
        self,
        vocabulary_size: int,
        context_length: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        embedding_dropout_rate: float = 0.0,
        attention_dropout_rate: float = 0.0,
        residual_dropout_rate: float = 0.0,
        layer_norm_epsilon: float = 1e-5,
        attention_use_bias: bool = False,
        ffn_use_bias: bool = True,
        output_use_bias: bool = False,
        tie_token_embeddings: bool = False,
        seed: int | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        for name, value in (
            ("vocabulary_size", vocabulary_size),
            ("context_length", context_length),
            ("d_model", d_model),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
            ("d_ff", d_ff),
        ):
            _validate_positive_int(name, value)
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size 必须至少为 2。")
        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除。")
        if d_ff <= d_model:
            raise ValueError("d_ff 必须大于 d_model。")
        for name, value in (
            ("embedding_dropout_rate", embedding_dropout_rate),
            ("attention_dropout_rate", attention_dropout_rate),
            ("residual_dropout_rate", residual_dropout_rate),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} 必须是数值。")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) < 1.0:
                raise ValueError(f"{name} 必须位于 [0, 1)。")
        if isinstance(layer_norm_epsilon, bool) or not isinstance(
            layer_norm_epsilon, (int, float)
        ):
            raise TypeError("layer_norm_epsilon 必须是数值。")
        if not math.isfinite(float(layer_norm_epsilon)) or layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon 必须是有限正数。")
        for name, value in (
            ("attention_use_bias", attention_use_bias),
            ("ffn_use_bias", ffn_use_bias),
            ("output_use_bias", output_use_bias),
            ("tie_token_embeddings", tie_token_embeddings),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} 必须是布尔值。")
        if tie_token_embeddings:
            raise ValueError("阶段 F 不共享 token embedding 与输出投影。")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise TypeError("seed 必须是整数或 None。")

        self.vocabulary_size = vocabulary_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_ff = d_ff
        self.embedding_dropout_rate = float(embedding_dropout_rate)
        self.attention_dropout_rate = float(attention_dropout_rate)
        self.residual_dropout_rate = float(residual_dropout_rate)
        self.layer_norm_epsilon = float(layer_norm_epsilon)
        self.attention_use_bias = attention_use_bias
        self.ffn_use_bias = ffn_use_bias
        self.output_use_bias = output_use_bias
        self.tie_token_embeddings = tie_token_embeddings
        self.seed = seed

        self.token_embedding = tf.keras.layers.Embedding(
            vocabulary_size, d_model, name="token_embedding"
        )
        self.position_embedding = tf.keras.layers.Embedding(
            context_length, d_model, name="position_embedding"
        )
        self.embedding_dropout = tf.keras.layers.Dropout(
            self.embedding_dropout_rate, seed=seed, name="embedding_dropout"
        )
        self.blocks = [
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                attention_dropout_rate=self.attention_dropout_rate,
                residual_dropout_rate=self.residual_dropout_rate,
                layer_norm_epsilon=self.layer_norm_epsilon,
                attention_use_bias=attention_use_bias,
                ffn_use_bias=ffn_use_bias,
                seed=None if seed is None else seed + 10 * (index + 1),
                name=f"block_{index}",
            )
            for index in range(num_layers)
        ]
        self.final_layer_norm = tf.keras.layers.LayerNormalization(
            epsilon=self.layer_norm_epsilon, name="final_layer_norm"
        )
        self.vocabulary_projection = tf.keras.layers.Dense(
            vocabulary_size, use_bias=output_use_bias, name="vocabulary_projection"
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        """按 `[B,T]` 输入显式建立 embedding、Block、LayerNorm 和输出头。"""

        shape = tf.TensorShape(input_shape)
        if shape.rank != 2:
            raise ValueError("decoder input_shape 必须是 [B,T]。")
        if shape[1] is not None and int(shape[1]) > self.context_length:
            raise ValueError("decoder input_shape 超过 context_length。")
        if not self.token_embedding.built:
            self.token_embedding.build(shape)
        if not self.position_embedding.built:
            self.position_embedding.build(tf.TensorShape([None]))
        hidden_shape = tf.TensorShape([shape[0], shape[1], self.d_model])
        for block in self.blocks:
            if not block.built:
                block.build(hidden_shape)
        if not self.final_layer_norm.built:
            self.final_layer_norm.build(hidden_shape)
        if not self.vocabulary_projection.built:
            self.vocabulary_projection.build(hidden_shape)
        super().build(shape)

    def _validate_input_ids(self, input_ids: tf.Tensor) -> tf.Tensor:
        values = tf.convert_to_tensor(input_ids)
        if not values.dtype.is_integer:
            raise TypeError("input_ids 必须是整数张量。")
        if values.shape.rank is None:
            raise ValueError("input_ids 的 rank 必须已知。")
        if values.shape.rank != 2:
            raise ValueError("input_ids 必须是 [B,T] 二维张量。")
        tf.debugging.assert_positive(tf.shape(values)[0], message="batch 不能为空。")
        tf.debugging.assert_positive(tf.shape(values)[1], message="sequence 不能为空。")
        tf.debugging.assert_less_equal(
            tf.shape(values)[1],
            self.context_length,
            message="sequence length 超过 context_length。",
        )
        tf.debugging.assert_greater_equal(values, 0, message="token ID 不能为负。")
        tf.debugging.assert_less(
            values, self.vocabulary_size, message="token ID 超出词表范围。"
        )
        return values

    def embedding_components(
        self, input_ids: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """返回 token、position 和相加后的表示，供形状与位置作用检查。"""

        values = self._validate_input_ids(input_ids)
        sequence_length = tf.shape(values)[1]
        token_embeddings = self.token_embedding(values)
        position_ids = tf.range(sequence_length)
        position_embeddings = self.position_embedding(position_ids)
        combined = token_embeddings + position_embeddings[tf.newaxis, :, :]
        return token_embeddings, position_embeddings, combined

    def call(
        self,
        input_ids: tf.Tensor,
        training: bool = False,
        return_attention_scores: bool = False,
    ) -> tf.Tensor | tuple[tf.Tensor, tuple[tf.Tensor, ...]]:
        """返回 `[B,T,V]` logits，可选返回每个 Block 的因果注意力概率。"""

        token_embeddings, position_embeddings, combined = self.embedding_components(
            input_ids
        )
        del token_embeddings, position_embeddings
        hidden = self.embedding_dropout(combined, training=training)
        attention_scores: list[tf.Tensor] = []
        for block in self.blocks:
            hidden, scores = block(
                hidden, training=training, return_attention_scores=True
            )
            attention_scores.append(scores)
        hidden = self.final_layer_norm(hidden)
        logits = self.vocabulary_projection(hidden)
        tf.debugging.assert_all_finite(logits, "decoder logits 包含 NaN 或 Infinity。")
        if return_attention_scores:
            return logits, tuple(attention_scores)
        return logits

    @property
    def expected_parameter_count(self) -> int:
        """按照当前实例配置返回理论参数量。"""

        token = self.vocabulary_size * self.d_model
        position = self.context_length * self.d_model
        attention = 4 * self.d_model * self.d_model
        if self.attention_use_bias:
            attention += 4 * self.d_model
        norms = 4 * self.d_model
        ffn = 2 * self.d_model * self.d_ff
        if self.ffn_use_bias:
            ffn += self.d_ff + self.d_model
        final_norm = 2 * self.d_model
        head = self.d_model * self.vocabulary_size
        if self.output_use_bias:
            head += self.vocabulary_size
        return token + position + self.num_layers * (attention + norms + ffn) + final_norm + head

    def get_config(self) -> dict[str, object]:
        config = super().get_config()
        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "context_length": self.context_length,
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "d_ff": self.d_ff,
                "embedding_dropout_rate": self.embedding_dropout_rate,
                "attention_dropout_rate": self.attention_dropout_rate,
                "residual_dropout_rate": self.residual_dropout_rate,
                "layer_norm_epsilon": self.layer_norm_epsilon,
                "attention_use_bias": self.attention_use_bias,
                "ffn_use_bias": self.ffn_use_bias,
                "output_use_bias": self.output_use_bias,
                "tie_token_embeddings": self.tie_token_embeddings,
                "seed": self.seed,
            }
        )
        return config
