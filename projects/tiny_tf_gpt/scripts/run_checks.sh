#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"

bash scripts/tf_python.sh -m pip check
bash scripts/tf_python.sh -m compileall -q src scripts tests
bash scripts/tf_python.sh scripts/check_environment.py
bash scripts/tf_python.sh scripts/run_foundations.py
bash scripts/tf_python.sh scripts/run_stage_b.py
bash scripts/tf_python.sh scripts/build_stage_b_notebook.py
bash scripts/tf_python.sh scripts/download_text_data.py --dry-run
if [[ -f data/raw/tiny_shakespeare.txt ]]; then
  bash scripts/tf_python.sh scripts/prepare_char_data.py
  bash scripts/tf_python.sh scripts/build_stage_c_notebook.py
  bash scripts/tf_python.sh scripts/run_stage_d_bigram.py --dry-run
  bash scripts/tf_python.sh scripts/run_stage_e_attention.py --dry-run
  bash scripts/tf_python.sh scripts/run_stage_f_decoder.py --dry-run
else
  echo "Stage C raw text is absent; run download_text_data.py --execute to rebuild data artifacts."
fi
bash scripts/tf_python.sh -m unittest discover -s tests -v
