#!/usr/bin/env python3
"""离线清洗、切分并编码阶段 C 语料，生成公开统计和本地缓存。"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiny_tf_gpt.data.char_tokenizer import CharTokenizer  # noqa: E402
from tiny_tf_gpt.data.clean import clean_utf8_text  # noqa: E402
from tiny_tf_gpt.data.config import load_stage_c_config  # noqa: E402
from tiny_tf_gpt.data.dataset import (  # noqa: E402
    assert_shifted_targets,
    build_language_model_windows,
    make_language_model_dataset,
)
from tiny_tf_gpt.data.download import sha256_file  # noqa: E402
from tiny_tf_gpt.data.split import continuous_split  # noqa: E402


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    config_path = PROJECT_ROOT / "configs" / "stage_c_char_data.json"
    config = load_stage_c_config(config_path)
    raw_path = PROJECT_ROOT / "data" / "raw" / config.raw_filename
    if not raw_path.exists():
        raise FileNotFoundError("原始文本不存在，请先运行 download_text_data.py --execute。")
    raw_sha256 = sha256_file(raw_path)
    if raw_sha256 != config.expected_sha256:
        raise ValueError("原始文本哈希与冻结配置不一致，拒绝生成派生数据。")

    cleaned = clean_utf8_text(raw_path.read_bytes())
    partitions = continuous_split(
        cleaned.text,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        test_fraction=config.test_fraction,
    )
    tokenizer = CharTokenizer.fit(partitions["train"].text, unknown_token=config.unknown_token)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_rows: list[dict[str, object]] = []
    total_windows = 0
    for name in ("train", "validation", "test"):
        partition = partitions[name]
        encoded = tokenizer.encode(partition.text)
        windows = build_language_model_windows(
            encoded.token_ids,
            context_length=config.context_length,
            stride=config.window_stride,
        )
        assert_shifted_targets(windows.inputs, windows.targets)
        # 处理后的纯文本和 token ID 可由原始文件重建，因此只保留在忽略目录。
        (processed_dir / f"{name}.txt").write_text(partition.text, encoding="utf-8", newline="\n")
        _write_json(processed_dir / f"{name}_token_ids.json", list(encoded.token_ids))
        split_rows.append(
            {
                "name": name,
                "start": partition.start,
                "end_exclusive": partition.end_exclusive,
                "character_count": len(partition.text),
                "sha256": partition.sha256,
                "unknown_character_count": encoded.unknown_count,
                "unknown_character_types": len(encoded.unknown_characters),
                "window_count": len(windows.inputs),
                "batch_count": math.ceil(len(windows.inputs) / config.batch_size),
                "first_window_start": int(windows.start_offsets[0]),
                "last_window_start": int(windows.start_offsets[-1]),
            }
        )
        total_windows += len(windows.inputs)
        if name == "train":
            dataset = make_language_model_dataset(
                windows,
                batch_size=config.batch_size,
                seed=config.seed,
                shuffle=True,
                shuffle_buffer_size=config.shuffle_buffer_size,
                drop_remainder=config.drop_remainder,
                reshuffle_each_iteration=config.reshuffle_each_iteration,
            )
            first_inputs, first_targets = next(iter(dataset))
            first_batch_shapes = {
                "inputs": first_inputs.shape.as_list(),
                "targets": first_targets.shape.as_list(),
            }

    manifest_dir = PROJECT_ROOT / "data" / "manifests"
    source_manifest = {
        "schema_version": "tiny_tf_gpt.source_manifest.v1",
        "source_id": config.source_id,
        "title": config.title,
        "author": config.author,
        "language": config.language,
        "source_page": config.source_page,
        "download_url": config.download_url,
        "license_page": config.license_page,
        "download_verified_on": config.snapshot_verified_on,
        "raw_byte_count": raw_path.stat().st_size,
        "raw_sha256": raw_sha256,
        "redistribution_policy": "raw_text_not_committed",
    }
    split_manifest = {
        "schema_version": "tiny_tf_gpt.continuous_split.v1",
        "clean_sha256": cleaned.clean_sha256,
        "total_character_count": cleaned.clean_character_count,
        "split_method": "continuous_character_ranges",
        "fractions": {
            "train": config.train_fraction,
            "validation": config.validation_fraction,
            "test": config.test_fraction,
        },
        "partitions": split_rows,
        "boundary_checks": {
            "ordered": all(
                split_rows[index]["end_exclusive"] == split_rows[index + 1]["start"]
                for index in range(2)
            ),
            "full_coverage": split_rows[0]["start"] == 0
            and split_rows[-1]["end_exclusive"] == cleaned.clean_character_count,
            "windows_built_after_split": True,
        },
    }
    tokenizer.save(manifest_dir / "char_vocabulary.json")
    _write_json(manifest_dir / "source_manifest.json", source_manifest)
    _write_json(manifest_dir / "split_manifest.json", split_manifest)

    report = {
        "schema_version": "tiny_tf_gpt.stage_c_report.v1",
        "status": "verified",
        "source": source_manifest,
        "cleaning": {
            "encoding": config.encoding,
            "raw_character_count": cleaned.raw_character_count,
            "clean_character_count": cleaned.clean_character_count,
            "line_count": cleaned.line_count,
            "clean_sha256": cleaned.clean_sha256,
            "transformations": list(cleaned.transformations),
        },
        "split": split_manifest,
        "vocabulary": {
            "construction_scope": "train_only",
            "vocabulary_size": tokenizer.vocabulary_size,
            "unknown_token": tokenizer.unknown_token,
            "unknown_token_id": tokenizer.unknown_token_id,
            "fingerprint_sha256": tokenizer.to_public_dict()["fingerprint_sha256"],
        },
        "language_model_windows": {
            "context_length": config.context_length,
            "window_stride": config.window_stride,
            "batch_size": config.batch_size,
            "shuffle_buffer_size": config.shuffle_buffer_size,
            "reshuffle_each_iteration": config.reshuffle_each_iteration,
            "drop_remainder": config.drop_remainder,
            "total_window_count": total_windows,
            "train_first_batch_shapes": first_batch_shapes,
            "target_rule": "targets are inputs shifted one character to the right",
        },
        "boundaries": {
            "raw_text_committed": False,
            "processed_text_committed": False,
            "model_trained": False,
            "validation_or_test_used_to_build_vocabulary": False,
        },
    }
    _write_json(PROJECT_ROOT / "reports" / "stage_c_data_report.json", report)
    print(json.dumps(report["boundaries"] | {"status": report["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
