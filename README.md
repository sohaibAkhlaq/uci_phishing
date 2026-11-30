# Phishing Website Detection with Perceptron and MLP (Week 15 OEL)

Classifies websites from the UCI Phishing Websites dataset (ID 327) with a NumPy
perceptron, a NumPy MLP and a PyTorch MLP. Positive class (1) = phishing. Seed 42.

## Team

| name | GitHub / username |
|---|---|
| Abdul Mateen | `mateen_arch` |
| Sohaib | `sohaibAkhlaq` |
| Shaiman | `ShaimanQasir` |
| Hasaam | `M_Hasaam` |
| Abdullah | `abdy879` |

## Setup (6 commands)

Needs Python 3.10 or 3.11 (the pinned `torch` has no wheels for newer versions).
Commands are for Windows PowerShell; on Linux or macOS the second one is
`source .venv/bin/activate`. The first data step downloads the dataset once; later
runs work offline.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data
jupyter nbconvert --to notebook --execute --inplace notebooks/phishing_oel.ipynb
pytest -q
```

## Demo and report check

```powershell
python demo.py --index 0          # one sample from the test split
python demo.py                    # prompts for an index or 30 feature values
python check_report.py            # report numbers against results/
python present.py                 # one-screen summary of saved results
python demo_samples.py            # 8 ready-made sample websites (incl. mistakes)
python demo_samples.py --whatif 1 sslfinal_state=1 url_of_anchor=1
python check_final.py             # all final checks, PASS or FAIL
```

## Layout

| path | content |
|---|---|
| `src/data.py` | load, recode, deduplicate, split, scale |
| `src/perceptron.py`, `src/mlp_numpy.py` | Stage 2 models, NumPy only |
| `src/mlp_torch.py`, `src/search.py`, `src/final.py` | Stage 3 training, grid, single test evaluation |
| `src/eda.py`, `src/stage2a.py`, `src/stage2b.py`, `src/stage2c.py`, `src/analysis.py` | experiments and figures |
| `notebooks/phishing_oel.ipynb` | executed notebook |
| `report/report.md` | report |
| `results/`, `figures/`, `models/` | saved numbers, plots, checkpoint and scaler |

## The test set is used once

`results/test_metrics.json` and `results/test_eval_log.txt` record the single test
evaluation. While they exist, re-running the notebook loads the saved results and
does not evaluate the test split again. The code stops with an error if the chosen
configuration differs from the evaluated one, or if the log exists without the
metrics file. Do not delete these files to get a different test score.
The demo predicts one stored sample at a time and is not used for any model choice.

## Reproducibility

The pinned versions in `requirements.txt` are the ones the committed results were
produced with, on Windows 11, CPU only, Python 3.11.9. Other versions or hardware can change
the training results slightly.

## Libraries used and their documentation

- NumPy: https://numpy.org/doc/
- PyTorch (`nn`, `optim.Adam`, `BCEWithLogitsLoss`, `DataLoader`, `save`/`load`): https://pytorch.org/docs/stable/
- scikit-learn (`train_test_split`, `StandardScaler`, `make_moons`, metric cross-check): https://scikit-learn.org/stable/
- ucimlrepo: https://github.com/uci-ml-repo/ucimlrepo
- pandas: https://pandas.pydata.org/docs/ and Matplotlib: https://matplotlib.org/stable/
- Dataset: https://archive.ics.uci.edu/dataset/327/phishing+websites
