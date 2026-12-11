#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" -B "$(dirname "$0")/judge.py" "$@"
