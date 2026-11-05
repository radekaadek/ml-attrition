# ml-attrition

Paper: `paper/paper.pdf` (source `paper/paper.tex`).

Reproduce (uv venv, Python 3.12): `uv pip install --python .venv/bin/python -r <deps in pyproject.toml>`; download the Kaggle dataset into `data/` (kagglehub, `pavansubhasht/ibm-hr-analytics-attrition-dataset`); then from `src/`: `../.venv/bin/python run_experiments.py && ../.venv/bin/python explain.py`; `cd paper && tectonic paper.tex`.
