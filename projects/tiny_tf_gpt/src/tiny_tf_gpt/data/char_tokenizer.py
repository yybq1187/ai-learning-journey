"""只使用训练集建立确定性的字符词表。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EncodedText:
    """编码结果以及未知字符统计。"""

    token_ids: tuple[int, ...]
    unknown_count: int
    unknown_characters: tuple[str, ...]


@dataclass(frozen=True)
class CharTokenizer:
    """字符到整数 ID 的双向映射；0 始终保留给未知字符。"""

    tokens: tuple[str, ...]
    unknown_token: str = "[UNK]"
    unknown_token_id: int = 0

    def __post_init__(self) -> None:
        if self.unknown_token_id != 0:
            raise ValueError("unknown_token_id 必须为 0。")
        if not self.unknown_token:
            raise ValueError("unknown_token 不能为空。")
        if any(len(token) != 1 for token in self.tokens):
            raise ValueError("字符词表中的普通 token 必须恰好是一个字符。")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("字符词表不能包含重复字符。")
        if tuple(sorted(self.tokens)) != self.tokens:
            raise ValueError("字符词表必须按 Unicode 码点排序。")

    @classmethod
    def fit(cls, train_text: str, *, unknown_token: str = "[UNK]") -> "CharTokenizer":
        """仅从训练文本建立词表；验证集和测试集不会影响词表。"""

        if not train_text:
            raise ValueError("训练文本不能为空。")
        return cls(tokens=tuple(sorted(set(train_text))), unknown_token=unknown_token)

    @property
    def vocabulary_size(self) -> int:
        return len(self.tokens) + 1

    @property
    def token_to_id(self) -> dict[str, int]:
        return {token: index + 1 for index, token in enumerate(self.tokens)}

    def encode(self, text: str) -> EncodedText:
        """把每个 Unicode 字符映射为整数；未见字符映射到 0。"""

        mapping = self.token_to_id
        ids: list[int] = []
        unknown: set[str] = set()
        for character in text:
            token_id = mapping.get(character, self.unknown_token_id)
            ids.append(token_id)
            if token_id == self.unknown_token_id:
                unknown.add(character)
        return EncodedText(tuple(ids), sum(value == 0 for value in ids), tuple(sorted(unknown)))

    def decode(self, token_ids: Iterable[int]) -> str:
        """把 ID 还原为文本；未知或越界 ID 显示为 `[UNK]`。"""

        characters: list[str] = []
        for value in token_ids:
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError("token ID 必须是整数。")
            if value == self.unknown_token_id or value < 0 or value > len(self.tokens):
                characters.append(self.unknown_token)
            else:
                characters.append(self.tokens[value - 1])
        return "".join(characters)

    def to_public_dict(self) -> dict[str, object]:
        """返回可公开、可重建映射的词表对象。"""

        entries = [{"id": 0, "token": self.unknown_token}]
        entries.extend({"id": index + 1, "token": token} for index, token in enumerate(self.tokens))
        fingerprint_input = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
        return {
            "schema_version": "tiny_tf_gpt.char_vocabulary.v1",
            "construction_scope": "train_only",
            "unknown_token": self.unknown_token,
            "unknown_token_id": self.unknown_token_id,
            "vocabulary_size": self.vocabulary_size,
            "entries": entries,
            "fingerprint_sha256": hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest(),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_public_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != "tiny_tf_gpt.char_vocabulary.v1":
            raise ValueError("不支持的字符词表格式。")
        entries = data.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("字符词表 entries 必须是非空数组。")
        expected_ids = list(range(len(entries)))
        actual_ids = [entry.get("id") for entry in entries if isinstance(entry, dict)]
        if actual_ids != expected_ids or len(actual_ids) != len(entries):
            raise ValueError("字符词表 ID 必须从 0 连续递增。")
        if entries[0].get("token") != data.get("unknown_token"):
            raise ValueError("词表第 0 项必须是 unknown_token。")
        tokenizer = cls(
            tokens=tuple(entry["token"] for entry in entries[1:]),
            unknown_token=data["unknown_token"],
            unknown_token_id=data["unknown_token_id"],
        )
        if tokenizer.to_public_dict()["fingerprint_sha256"] != data.get("fingerprint_sha256"):
            raise ValueError("字符词表指纹不匹配。")
        return tokenizer
