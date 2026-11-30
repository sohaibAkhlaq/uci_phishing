# Project: Phishing Website Detection with Perceptron and MLP (Week 15 OEL)

## Goal
Build a neural-network classification system on the UCI Phishing Websites dataset (ID 327),
following the Week 15 lab manual and the OEL specification. Deliver an executed Jupyter
notebook with visible outputs, a 2-3 page report, and a Streamlit-free demo script.

## Hard rules (never break these)
1. The perceptron and MLP for Stage 2 (A, B, C) MUST be implemented from scratch with NumPy only.
   Do not use sklearn, torch or any ML library for those parts.
2. Stage 3 uses PyTorch. Do not use nn.Module shortcuts that hide the training loop; write it out.
3. Use seed 42 everywhere (numpy, torch, random_state, DataLoader generators). Log the seed.
4. The test set is touched exactly ONCE, after the best checkpoint is restored. Never use it for
   early stopping, epoch choice, threshold choice or hyperparameter choice.
5. Deduplicate BEFORE splitting. Split stratified 70/15/15 (train/val/test).
6. Fit the scaler on the training split only. Save it.
7. Map labels: -1 (phishing) -> 1, +1 (legitimate) -> 0. Positive class = phishing.
8. Every notebook cell must run top-to-bottom with outputs kept.
9. Never invent numbers. Every number in the report is read from a saved results file
   (results/*.json or results/*.csv) produced by the code.
10. Do not copy code from the internet. Write it yourself; cite any library docs used.

## Repository layout
phishing-oel/
CLAUDE.md
TASKS.md
README.md
requirements.txt
data/ (raw and processed data; gitignored)
src/
data.py (load, recode, deduplicate, split, scale)
perceptron.py (NumPy perceptron + activations)
mlp_numpy.py (NumPy MLP, forward/backward/update, momentum, adaptive LR)
mlp_torch.py (PyTorch MLP, training loop, early stopping, checkpoint)
metrics.py (accuracy, precision, recall, F1, ROC-AUC, confusion matrix)
utils.py (seeds, plotting helpers, JSON writers)
notebooks/
phishing_oel.ipynb
results/ (JSON/CSV outputs read by the report)
figures/ (PNG plots)
models/ (best checkpoint, scaler)
report/
report.md
tests/
test_data.py
test_perceptron.py
test_mlp_numpy.py


## Environment
- Python 3.10+. Create a venv in `.venv`.
- requirements.txt: numpy, pandas, matplotlib, scikit-learn (ONLY for data split, scaling
  metrics checks and ucimlrepo fetch; NOT for the Stage 2 models), torch, ucimlrepo,
  jupyter, nbconvert, pytest.

## Done definition (all must be true)
- `pytest -q` passes.
- Notebook executes end-to-end with `jupyter nbconvert --to notebook --execute --inplace`.
- results/ contains every number quoted in report/report.md.
- report/report.md has the sections listed in TASKS.md Task 14.