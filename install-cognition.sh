#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3.12 -m venv .venv
.venv/bin/python -m pip install 'torch==2.15.0' 'numpy==2.5.5'
.venv/bin/python cognition/check.py
