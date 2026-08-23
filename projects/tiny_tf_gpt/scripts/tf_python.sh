#!/usr/bin/env bash
set -euo pipefail

# 使用项目虚拟环境启动 Python，并在进程启动前设置 NVIDIA 动态库路径。
# LD_LIBRARY_PATH 必须在 Python 进程启动前存在；在 import tensorflow 后再修改
# 已经太晚，因此把这一步封装成统一入口。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "虚拟环境不存在：请先运行 scripts/setup_wsl.sh。" >&2
  exit 2
fi

SITE_PACKAGES="$(${PYTHON_BIN} -c 'import site; print(site.getsitepackages()[0])')"
NVIDIA_DIR="${SITE_PACKAGES}/nvidia"

case "${SITE_PACKAGES}" in
  "${VENV_DIR}"/*) ;;
  *)
    echo "拒绝使用虚拟环境之外的 site-packages：${SITE_PACKAGES}" >&2
    exit 3
    ;;
esac

shopt -s nullglob
nvidia_lib_dirs=("${NVIDIA_DIR}"/*/lib)
if [[ ${#nvidia_lib_dirs[@]} -eq 0 ]]; then
  echo "没有找到 NVIDIA 动态库目录。" >&2
  exit 4
fi

# 把数组转换为冒号分隔路径，并保留 WSL 驱动库与调用者已有路径。
library_path="$(IFS=:; echo "${nvidia_lib_dirs[*]}")"
export LD_LIBRARY_PATH="${library_path}:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export PATH="${VENV_DIR}/bin:${PATH}"

# 这些默认值必须在 Python 进程启动前设置。调用者仍可以显式覆盖它们，
# 方便后续把确定性开关作为单独实验变量。
export PYTHONHASHSEED="${PYTHONHASHSEED:-20260824}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

exec "${PYTHON_BIN}" "$@"
