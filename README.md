# misspec-sbi-toy

Detectable and absorbed misspecification in amortized SBI (toy-model phase). See CLAUDE.md, PLAN.md and reference/proposal.md.

## About

- Simulation-based inference (SBI) under simulator misspecification, on cheap toy models that mimic cosmological data: pixelized fields, power spectra, higher-order statistics, catalogs, tomographic channels.
- To first order, a simulator discrepancy splits into an *absorbed* part (along the model tangent space: it biases parameters and the fit stays acceptable) and a *detectable* part (orthogonal: it raises goodness-of-fit statistics but barely moves parameters).
- WP1 measures how detectable realistic discrepancies are (γ² = λ/b²). WP2 asks whether amortized influence maps predict the bias from K ≤ 5 paired runs of an alternative simulator. WP3 classifies misspecification regimes and routes each to a remedy.
- Heavy work is in `scripts/` (configs in `configs/`); the notebooks in `notebooks/` are the narrative and load results. All logic lives in `src/msbi/`.
- Realistic physical simulations are out of scope.

## Install

```bash
conda env create -f environment.yml      # creates the env `msbi` (conda-forge, python 3.14, pip)
conda activate msbi
pip install -r requirements-lock-macos-arm64.txt
pip install -e .
```

`requirements.txt` holds the looser pins used for the Linux verification (Python 3.13).

## Tests

```bash
pytest -q                 # from the repository root
pytest -q tests/test_geometry.py   # one module; after a failure re-run only the failing tests
```

Notebooks run headlessly with `papermill notebooks/X.ipynb /tmp/X.out.ipynb -k msbi`.

## Results

`results/` is **not tracked** (gitignored, apart from small CSVs in `results/summary/`). Heavy results are regenerated from `scripts/` plus `configs/`; each run writes `results/<experiment>/<run_id>/` with `config.yaml` and `meta.json`, and a script skips a run whose `meta.json` exists unless `--force` is given.

## License

BSD-3-Clause (see `LICENSE`).
