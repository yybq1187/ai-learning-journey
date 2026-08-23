#!/usr/bin/env bash
set -euo pipefail

# 始终从脚本所在位置解析项目根目录，避免调用者当前目录影响安装目标。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
DEPENDENCY_FILE="${PROJECT_DIR}/requirements.txt"

# 已生成锁定清单时优先使用实际解析版本；第一次建立项目时仍可以从
# 人工维护的 requirements.txt 解析并随后生成 lock 文件。
if [[ -f "${PROJECT_DIR}/requirements-wsl.lock.txt" ]]; then
  DEPENDENCY_FILE="${PROJECT_DIR}/requirements-wsl.lock.txt"
fi

cd "${PROJECT_DIR}"

# uv 的官方安装器默认写入用户级 .local/bin。把该目录加入当前脚本的
# PATH，不要求用户永久修改 shell 配置，也不把具体用户名写进项目。
export PATH="${HOME}/.local/bin:${PATH}"

# uv 缓存位于 WSL Linux 文件系统，而项目虚拟环境位于挂载的 E 盘，
# 两者不能建立硬链接。显式使用 copy 可以让重建行为和提示保持清楚。
export UV_LINK_MODE="copy"

if command -v uv >/dev/null 2>&1; then
  uv python install 3.13
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    uv venv --python 3.13 "${VENV_DIR}"
  fi
  uv pip install --python "${VENV_DIR}/bin/python" -r "${DEPENDENCY_FILE}"
  uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e .
elif command -v python3.13 >/dev/null 2>&1; then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python3.13 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  "${VENV_DIR}/bin/python" -m pip install -r "${DEPENDENCY_FILE}"
  "${VENV_DIR}/bin/python" -m pip install --no-deps -e .
else
  echo "未找到 uv 或 Python 3.13。请先安装其中之一，再重新运行本脚本。" >&2
  exit 2
fi

# TensorFlow 官方文档说明：`tensorflow[and-cuda]` 的 NVIDIA 动态库在部分
# Linux/WSL 虚拟环境中不会自动被发现，需要在 TensorFlow 包目录建立链接。
bash "${PROJECT_DIR}/scripts/configure_wsl_gpu.sh"

bash "${PROJECT_DIR}/scripts/tf_python.sh" -c \
  'import sys; import tensorflow as tf; print(f"python={sys.version.split()[0]}"); print(f"tensorflow={tf.__version__}")'
