"""阶段 C 配置、哈希与受控下载测试。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tiny_tf_gpt.data.config import load_stage_c_config
from tiny_tf_gpt.data.download import download_verified_text, sha256_file


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "stage_c_char_data.json"


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.position = 0

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        chunk = self.payload[self.position : self.position + size]
        self.position += len(chunk)
        return chunk


class StageCConfigTests(unittest.TestCase):
    def test_project_config_is_valid(self) -> None:
        config = load_stage_c_config(CONFIG)
        self.assertEqual(config.context_length, 128)
        self.assertEqual(config.unknown_token_id, 0)

    def test_unknown_config_field_is_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["typo"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_stage_c_config(path)

    def test_invalid_fraction_sum_is_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["test_fraction"] = 0.1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "之和"):
                load_stage_c_config(path)

    def test_non_https_download_url_is_rejected(self) -> None:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["download_url"] = "http://example.com/data.txt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                load_stage_c_config(path)


class DownloadTests(unittest.TestCase):
    def test_sha256_file_matches_known_digest(self) -> None:
        fixture = ROOT / "tests" / "fixtures" / "stage_c_self_authored.txt"
        self.assertEqual(sha256_file(fixture), hashlib.sha256(fixture.read_bytes()).hexdigest())

    def test_download_writes_only_verified_payload(self) -> None:
        payload = b"self-authored fixture\n"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "raw.txt"
            with patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
                result = download_verified_text(
                    "https://example.test/raw.txt",
                    target,
                    expected_sha256=expected,
                    max_bytes=1024,
                    allowed_hosts={"example.test"},
                )
            self.assertEqual(result.status, "downloaded")
            self.assertEqual(target.read_bytes(), payload)

    def test_bad_download_hash_does_not_replace_existing_file(self) -> None:
        old = b"old incomplete file"
        new = b"unexpected body"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "raw.txt"
            target.write_bytes(old)
            with patch("urllib.request.urlopen", return_value=_FakeResponse(new)):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    download_verified_text(
                        "https://example.test/raw.txt",
                        target,
                        expected_sha256="0" * 64,
                        max_bytes=1024,
                        allowed_hosts={"example.test"},
                    )
            self.assertEqual(target.read_bytes(), old)

    def test_unknown_download_host_is_rejected_before_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("urllib.request.urlopen") as mocked:
                with self.assertRaisesRegex(ValueError, "允许主机"):
                    download_verified_text(
                        "https://untrusted.test/raw.txt",
                        Path(directory) / "raw.txt",
                        expected_sha256="0" * 64,
                        max_bytes=1024,
                        allowed_hosts={"example.test"},
                    )
                mocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
