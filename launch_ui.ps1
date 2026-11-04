#!/usr/bin/env pwsh
# Simple launcher for the Streamlit UI (portable: uses the venv if present).

Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    & $venvPython -m streamlit run app.py
} else {
    python -m streamlit run app.py
}
