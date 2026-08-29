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
bash scripts/tf_python.sh -m unittest discover -s tests -v
