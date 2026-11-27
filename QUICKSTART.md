# Quick start

Install the wheel from a verified release or install this source checkout into a fresh
Python 3.12 virtual environment. The calculator and local web UI run without model weights.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
revolution-x-serve --port 8000
```

Open [the local interface](http://127.0.0.1:8000), enable verified arithmetic and
try `احسب ٢١ × ٤`. Use the MLX instructions in [Installation](INSTALLATION.md)
for model generation on Apple Silicon. The API listens on loopback by default.
