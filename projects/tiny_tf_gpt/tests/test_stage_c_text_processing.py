"""阶段 C 文本清洗、连续切分和训练集词表测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tiny_tf_gpt.data.char_tokenizer import CharTokenizer
from tiny_tf_gpt.data.clean import clean_utf8_text
from tiny_tf_gpt.data.split import continuous_split


class CleaningTests(unittest.TestCase):
    def test_bom_and_windows_newlines_are_normalized(self) -> None:
        result = clean_utf8_text("\ufeffA\r\nB\rC".encode("utf-8"))
        self.assertEqual(result.text, "A\nB\nC\n")
        self.assertIn("removed_utf8_bom", result.transformations)
        self.assertIn("normalized_newlines_to_lf", result.transformations)

    def test_punctuation_case_and_spaces_are_preserved(self) -> None:
        text = "MiXeD  Case!\n"
        self.assertEqual(clean_utf8_text(text.encode()).text, text)

    def test_invalid_utf8_is_rejected(self) -> None:
        with self.assertRaises(UnicodeDecodeError):
            clean_utf8_text(b"\xff\xfe")

    def test_nul_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "NUL"):
            clean_utf8_text(b"a\x00b")


class SplitTests(unittest.TestCase):
    def test_continuous_ranges_cover_text_without_overlap(self) -> None:
        text = "0123456789" * 10
        parts = continuous_split(
            text, train_fraction=0.8, validation_fraction=0.1, test_fraction=0.1
        )
        ordered = [parts[name] for name in ("train", "validation", "test")]
        self.assertEqual("".join(part.text for part in ordered), text)
        self.assertEqual(ordered[0].end_exclusive, ordered[1].start)
        self.assertEqual(ordered[1].end_exclusive, ordered[2].start)

    def test_bad_fraction_sum_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "之和"):
            continuous_split("abcdef", train_fraction=0.8, validation_fraction=0.1, test_fraction=0.2)


class CharTokenizerTests(unittest.TestCase):
    def test_vocabulary_is_sorted_and_train_only(self) -> None:
        tokenizer = CharTokenizer.fit("caba")
        self.assertEqual(tokenizer.tokens, ("a", "b", "c"))
        self.assertNotIn("z", tokenizer.tokens)

    def test_round_trip_for_known_characters(self) -> None:
        tokenizer = CharTokenizer.fit("abc")
        encoded = tokenizer.encode("cab")
        self.assertEqual(tokenizer.decode(encoded.token_ids), "cab")
        self.assertEqual(encoded.unknown_count, 0)

    def test_unseen_validation_character_maps_to_zero(self) -> None:
        tokenizer = CharTokenizer.fit("ab")
        encoded = tokenizer.encode("az")
        self.assertEqual(encoded.token_ids, (1, 0))
        self.assertEqual(encoded.unknown_characters, ("z",))

    def test_save_and_load_preserve_mapping(self) -> None:
        tokenizer = CharTokenizer.fit("bca")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            tokenizer.save(path)
            restored = CharTokenizer.load(path)
        self.assertEqual(restored.to_public_dict(), tokenizer.to_public_dict())

    def test_modified_vocabulary_fingerprint_is_rejected(self) -> None:
        tokenizer = CharTokenizer.fit("abc")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            tokenizer.save(path)
            content = path.read_text(encoding="utf-8").replace(
                tokenizer.to_public_dict()["fingerprint_sha256"], "0" * 64
            )
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "指纹"):
                CharTokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
