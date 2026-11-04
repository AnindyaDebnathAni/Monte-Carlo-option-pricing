#!/usr/bin/env bash
# Run the Streamlit web UI from this project directory.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x ".venv/bin/python" ]]; then
    exec .venv/bin/python -m streamlit run app.py
fi

exec python3 -m streamlit run app.py
