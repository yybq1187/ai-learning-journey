"""以内容哈希为边界下载阶段 C 原始文本。"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class DownloadResult:
    """下载完成后可以公开记录、但不包含本地绝对路径的结果。"""

    status: str
    byte_count: int
    sha256: str


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """流式计算 SHA-256，避免一次把整个文件读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified_text(
    url: str,
    target: Path,
    *,
    expected_sha256: str,
    max_bytes: int,
    allowed_hosts: set[str],
    timeout_seconds: float = 60.0,
) -> DownloadResult:
    """下载到同目录临时文件，校验大小和哈希后再原子替换目标。

    已存在且哈希正确的文件会直接复用。哈希不一致的现有文件不会被当作
    可用缓存；下载失败时临时文件会被删除，避免留下看似完整的半截语料。
    """

    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise ValueError("下载 URL 必须是允许主机上的 HTTPS 地址。")
    if max_bytes < 1:
        raise ValueError("max_bytes 必须是正整数。")
    if target.exists() and sha256_file(target) == expected_sha256:
        return DownloadResult("reused_verified_file", target.stat().st_size, expected_sha256)

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary_path = Path(temporary_name)
    byte_count = 0
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "tiny-tf-gpt-learning/0.1"})
        with os.fdopen(descriptor, "wb") as destination:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                while chunk := response.read(64 * 1024):
                    byte_count += len(chunk)
                    if byte_count > max_bytes:
                        raise ValueError("下载内容超过配置的最大字节数。")
                    destination.write(chunk)
                    digest.update(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"原始语料 SHA-256 不匹配: expected={expected_sha256}, actual={actual_sha256}"
            )
        os.replace(temporary_path, target)
        return DownloadResult("downloaded", byte_count, actual_sha256)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary_path.unlink(missing_ok=True)
        raise
