#!/usr/bin/env bash
set -euo pipefail

# 依据 TensorFlow 官方 pip 安装说明，为虚拟环境中的 NVIDIA 动态库建立
# 可发现链接。这个脚本只修改项目内被 Git 忽略的 .venv，不修改系统 CUDA。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "虚拟环境不存在：请先运行 scripts/setup_wsl.sh。" >&2
  exit 2
fi

SITE_PACKAGES="$(${PYTHON_BIN} -c 'import site; print(site.getsitepackages()[0])')"
TENSORFLOW_DIR="${SITE_PACKAGES}/tensorflow"
NVIDIA_DIR="${SITE_PACKAGES}/nvidia"

# 在执行链接操作前验证解析后的绝对路径仍位于目标虚拟环境中。
case "${SITE_PACKAGES}" in
  "${VENV_DIR}"/*) ;;
  *)
    echo "拒绝修改虚拟环境之外的 site-packages：${SITE_PACKAGES}" >&2
    exit 3
    ;;
esac

if [[ ! -d "${TENSORFLOW_DIR}" || ! -d "${NVIDIA_DIR}" ]]; then
  echo "未找到 TensorFlow 或 NVIDIA pip 包目录。" >&2
  exit 4
fi

shopt -s nullglob
library_files=("${NVIDIA_DIR}"/*/lib/*.so*)
if [[ ${#library_files[@]} -eq 0 ]]; then
  echo "没有找到 NVIDIA 共享库。" >&2
  exit 5
fi

link_count=0
for library_path in "${library_files[@]}"; do
  library_name="$(basename "${library_path}")"
  ln -sfn "${library_path}" "${TENSORFLOW_DIR}/${library_name}"
  link_count=$((link_count + 1))
done

ptxas_path="$(find "${NVIDIA_DIR}/cuda_nvcc" -type f -path '*/bin/ptxas' -print -quit 2>/dev/null || true)"
if [[ -n "${ptxas_path}" ]]; then
  ln -sfn "${ptxas_path}" "${VENV_DIR}/bin/ptxas"
fi

echo "Configured ${link_count} NVIDIA library links."
if [[ -n "${ptxas_path}" ]]; then
  echo "Configured ptxas link."
else
  echo "ptxas was not found; TensorFlow import can still be checked, but XLA compilation may be limited."
fi
