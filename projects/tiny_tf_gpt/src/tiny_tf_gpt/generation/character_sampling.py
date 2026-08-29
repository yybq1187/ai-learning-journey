"""使用 greedy 或 stateless categorical 完成可复现逐字符生成。"""

from __future__ import annotations

import math
from typing import Sequence

import tensorflow as tf

from tiny_tf_gpt.models.bigram import BigramLanguageModel


def choose_next_token(logits: tf.Tensor, *, temperature: float, seed: tuple[int, int]) -> int:
    """从一行 logits 选择下一个 token；温度 0 使用 greedy。"""

    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError("temperature 必须是数值。")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是有限非负数。")
    values = tf.convert_to_tensor(logits, dtype=tf.float32)
    tf.debugging.assert_rank(values, 1, message="logits 必须是一维。")
    tf.debugging.assert_all_finite(values, "logits 包含非有限数值。")
    if temperature == 0.0:
        return int(tf.argmax(values, output_type=tf.int32).numpy())
    sample = tf.random.stateless_categorical(
        values[tf.newaxis, :] / temperature,
        num_samples=1,
        seed=tf.constant(seed, dtype=tf.int32),
        dtype=tf.int32,
    )
    return int(sample[0, 0].numpy())


def generate_token_ids(
    model: BigramLanguageModel,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    temperature: float,
    base_seed: int,
) -> tuple[int, ...]:
    """仅依据最后一个字符循环生成，返回包含 prompt 的完整 ID。"""

    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须是非负整数。")
    values = [int(value) for value in prompt_ids]
    if not values:
        raise ValueError("prompt_ids 不能为空。")
    if min(values) < 0 or max(values) >= model.vocabulary_size:
        raise ValueError("prompt token ID 超出词表范围。")
    for step in range(max_new_tokens):
        logits = model.next_token_logits(tf.constant([values[-1]], dtype=tf.int32))[0]
        next_id = choose_next_token(
            logits,
            temperature=temperature,
            seed=(int(base_seed), int(step)),
        )
        values.append(next_id)
    return tuple(values)
