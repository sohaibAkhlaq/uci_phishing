# TASKS: execute in order. Verify each before moving on.

## Task 0: Setup
- Create the folder layout in CLAUDE.md. Create empty files where listed.
- Create requirements.txt and install into .venv.
- git init; first commit "chore: scaffold".
- VERIFY: `python -c "import numpy, torch, sklearn, ucimlrepo"` exits 0.

## Task 1: Data load, recode, deduplicate, split, scale (src/data.py)
- fetch_ucirepo(id=327). Features: 30 columns in {-1,0,1}. Target: "Result".
- Recode target: -1 -> 1 (phishing), +1 -> 0 (legitimate).
- Report counts BEFORE dedup: rows, phishing, legitimate, exact duplicate rows
  (count rows that have an identical feature vector and label).
- Drop exact duplicates (keep first). Save counts to results/data_summary.json.
- Stratified split 70/15/15 with seed 42. Save split indices to data/splits.npz.
- StandardScaler fit on train only. Save to models/scaler.joblib.
  Transform train/val/test. Return arrays.
- Functions: load_raw(), recode(), deduplicate(), make_splits(), fit_scaler().
- VERIFY: tests/test_data.py checks: no overlap between splits; class ratio in each
  split within 1 percentage point of full data; scaler mean ~0 on train.

## Task 2: Metrics module (src/metrics.py)
- Functions: confusion(y_true, y_pred) -> (TP,FP,TN,FN); accuracy, precision, recall, f1,
  roc_auc (implement ROC-AUC by rank statistic; no sklearn needed in the function itself),
  report_dict(y_true, y_score, threshold=0.5).
- VERIFY: unit tests on hand-computed toy arrays.

## Task 3: Stage 1 EDA (notebook section 1)
- In notebook: class balance bar chart, feature value counts per feature (-1/0/1),
  correlation heatmap of the 30 features, duplicate count.
- Write 5-8 sentences of interpretation in markdown cells: class balance, duplicates,
  whether a linear boundary is plausible (use the perceptron result later to confirm).
- Save figures to figures/ and key numbers to results/eda.json.

## Task 4: Stage 2A, perceptron (src/perceptron.py)
- Implement Perceptron class: step activation, weights w and bias b, fit(X, y, lr, epochs),
  predict. Classical rule: w += lr*(y-yhat)*x, b += lr*(y-yhat).
- Also implement activation functions: step, sigmoid, linear, with their derivatives.
- Experiments (save to results/stage2a.json):
  a) AND and OR truth tables: train, report final predictions and number of epochs to converge.
  b) XOR with the same perceptron: show it never converges (record max errors per epoch).
  c) Learning-rate sweep lr in [0.01, 0.1, 0.5, 1.0] on the AND data and on the real training
     data (first 2 features, or PCA-2): record epochs to converge and final training error.
  d) Activation comparison on a 2D dataset (sklearn make_moons used ONLY to generate data
     for this demo): plot decision boundaries for step, sigmoid and linear output units.
     Explain why step gives hard boundaries, sigmoid gives soft ones, linear gives a
     regression-like output that does not match 0/1 labels.
- Plots to figures/: AND/OR boundary, XOR failure, lr sweep, activation boundaries.
- VERIFY: tests/test_perceptron.py: AND converges to 100% accuracy; OR converges; XOR does not.

## Task 5: Stage 2B, MLP from scratch (src/mlp_numpy.py)
- Implement class MLP_NumPy: layers configurable (e.g. [2,4,1]), sigmoid hidden activation,
  sigmoid output, binary cross-entropy loss.
- Methods: forward(X) caching activations; backward(X, y) returning dW, db for every layer
  via the chain rule; step(lr) updating parameters; fit(X, y, lr, epochs, momentum=0.0).
- Momentum: maintain velocity v = momentum*v - lr*grad; w += v. Implement this in step().
- Train on XOR with [2,4,1]; record loss per epoch; reach 100% accuracy on XOR.
- Compare with a single-layer model (same training, no hidden layer) on XOR: it must fail.
- Save to results/stage2b.json: final XOR predictions, loss curve, single-layer failure.
- VERIFY: tests/test_mlp_numpy.py: finite-difference gradient check on a tiny net
  (relative error < 1e-5 for every weight).

## Task 6: Stage 2C, hand-verified backprop and optimisation (notebook section)
- Hand-verification: use a fixed tiny network, weights [w1=0.1,w2=0.2; w3=0.3]... (or a
  2-2-1 net with fixed numbers). Write the forward values, loss, and gradient
  dL/dw by hand in a markdown cell (show equations). Compute one update with lr=0.5.
- In code, reproduce the same numbers from MLP_NumPy with those weights. Assert equality to
  1e-8 and print both. Save to results/handcheck.json.
- Momentum experiment on the REAL data (not XOR): NumPy MLP [30,16,1] with momentum 0.0
  versus 0.9, same seeds 0-4, same lr 0.05, same epochs. Save loss curves and final
  validation loss to results/momentum.json. Plot mean and spread across seeds.
- Adaptive learning rate: implement one method (RMSProp or step decay). Compare fixed
  lr=0.05 against adaptive over the same seeds. Save results/adaptive.json.
- Interpret every curve in a markdown cell.

## Task 7: Stage 3A, PyTorch MLP architecture and training loop (src/mlp_torch.py)
- Class FashionMLP-style: PhishMLP(nn.Module) with configurable hidden sizes, activation
  (relu/sigmoid/tanh), dropout. Output: one logit (use BCEWithLogitsLoss; do NOT apply
  sigmoid inside the model).
- Write the training loop explicitly: optimizer.zero_grad(), loss.backward(), optimizer.step().
  Use model.train() for training and model.eval() plus torch.no_grad() for evaluation.
- Batch size 64. Optimizer SGD(momentum 0.9) or Adam: choose one and justify in the notebook.
- Early stopping: patience 10 on validation loss. Max epochs 200.
- Save best checkpoint (state_dict, epoch, val_loss) to models/best_model.pt whenever
  val loss improves. After training, restore from that file.
- Record train/val loss and accuracy per epoch to results/train_history.json.
- VERIFY: tests/test_mlp_numpy.py still passes; a 1-epoch smoke run completes.

## Task 8: Stage 3B, hyperparameter grid on validation ONLY
- Grid: hidden layers in [[16],[32,16],[64,32]], activation in [relu,tanh], dropout in
  [0.0,0.2], lr in [0.001,0.01]. Use seed 42 for each.
- Select by best validation loss. Never look at test during this step.
- Save the whole grid to results/grid.csv and the chosen config to results/best_config.json.
- Re-run the chosen config with 3 seeds to report mean and spread of validation metrics.

## Task 9: Final training and single test evaluation
- Train the chosen config with the checkpoint logic from Task 7.
- Restore best checkpoint.
- Evaluate on TEST exactly once: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
  at threshold 0.5. Save results/test_metrics.json. Log the timestamp so the single use
  is documented.
- Threshold analysis on VALIDATION only: precision-recall curve; pick a threshold by a stated
  rule (for example, maximise F2 on validation, because missed phishing costs more).
  Then report test metrics at that threshold as a second row, computed ONCE.
- VERIFY: results/test_metrics.json exists and was written only once (check the log).

## Task 10: Learning curves and overfitting analysis (notebook section)
- Plot train vs validation loss and accuracy per epoch (from train_history.json).
- Identify the epoch of best validation loss; comment on overfitting if train improves while
  val worsens. Save figures/learning_curves.png.

## Task 11: Error analysis and feature-group ablation (optional but recommended)
- List 10 misclassified test examples (feature values, true label, predicted probability).
- Discuss false positives vs false negatives in words (cost of missed phishing).
- Ablation (optional): group the 30 features into address-bar, abnormal, HTML/JS and
  domain-based groups; remove each group, retrain the chosen config with seed 42; record the
  validation loss change. Save results/ablation.json.

## Task 12: Notebook assembly
- Build notebooks/phishing_oel.ipynb with sections in this order: 1 Data and EDA;
  2A Perceptron and activations; 2B MLP and XOR; 2C backprop check and optimisation;
  3 PyTorch pipeline; 4 Results; 5 Error analysis and limitations.
- Import from src/ (do not paste the code into cells). Every cell runs top to bottom.
- VERIFY: `jupyter nbconvert --to notebook --execute --inplace notebooks/phishing_oel.ipynb`
  exits 0 and every code cell has an output.

## Task 13: Demo script
- Write demo.py: loads models/best_model.pt and models/scaler.joblib; asks for a feature
  vector (or a sample index from the test split) and prints probability, prediction and the
  true label. Works offline.
- VERIFY: `python demo.py --index 0` prints a result.

## Task 14: Report (report/report.md, 2-3 pages)
Sections in order: 1 Problem and dataset; 2 Stage 1 exploration and split; 3 Experimental
design; 4 Perceptron and activation findings; 5 MLP and XOR findings; 6 Optimisation findings
(momentum, adaptive LR, hand-check); 7 Final model and architecture choice; 8 Test results
and threshold; 9 Limitations and improvements; 10 Conclusion.
- Every number must match a file in results/. Add a table of sources at the end of section 10.
- VERIFY: a script check_report.py that finds every number in the report and confirms it
  appears in results/ (write it; run it).

## Task 15: Final checks
- `pytest -q` passes. Notebook executes. README explains setup in 6 commands.
- git log shows one commit per task.
- Print a checklist of OEL requirements (from CLAUDE.md Done definition) with pass/fail.