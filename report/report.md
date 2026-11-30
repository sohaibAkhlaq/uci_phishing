# Phishing Website Detection with Perceptron and MLP

**Team:** Abdul Mateen (`mateen_arch`), Sohaib (`sohaibAkhlaq`), Shaiman (`ShaimanQasir`), Hasaam (`M_Hasaam`), Abdullah (`abdy879`)

## 1 Problem and dataset

Phishing sites imitate trusted services to steal credentials. The task is to classify a website as phishing or legitimate from 30 pre-extracted features of its address bar, page content, HTML/JavaScript behaviour and domain. The data are the UCI *Phishing Websites* set (ID 327): 11055 rows, every feature coded in {-1, 0, 1}. The raw target is recoded from -1 to 1 (phishing, the positive class) and from +1 to 0 (legitimate).

## 2 Stage 1 exploration and split

The raw data hold 4898 phishing and 6157 legitimate rows (44.3% phishing). Of all rows, 5206 (47.1%) are exact copies of an earlier row. Left in place they would put identical examples in both training and test data, so they were removed **before** splitting. This leaves 5849 rows, 3019 phishing and 2830 legitimate (51.6% phishing). A further 128 rows share a feature vector with a row of the opposite label, so no model using these features can classify every row correctly.

The split is stratified 70/15/15: 4094 training, 877 validation and 878 test rows. The scaler is fitted on the training split only.

On the training split, `sslfinal_state` (r = -0.70) and `url_of_anchor` (r = -0.68) are far more associated with the label than the next feature (r = -0.38), and 10 features have an absolute correlation below 0.05. There are 25 feature pairs above 0.5 in absolute correlation, the largest 0.93. A linear boundary is therefore a plausible baseline but unlikely to be exact.

## 3 Experimental design

- **Seed.** 42 is used for splitting and all final training; the Stage 2 optimisation study repeats runs with seeds 0-4.
- **Stage 2** (perceptron and MLP) is written with NumPy only. scikit-learn is used for splitting, scaling, metric cross-checks and generating the two-moons demo data.
- **Stage 3** is a PyTorch MLP with an explicit training loop, one output logit, binary cross-entropy with logits, Adam, batch size 64, at most 200 epochs and early stopping with patience 10 on validation loss. The best checkpoint is restored.
- **Selection** uses validation data only: a grid of hidden layers [16], [32, 16], [64, 32]; ReLU or tanh; dropout 0.0 or 0.2; learning rate 0.001 or 0.01.
- **Test data** are evaluated once, after the checkpoint is restored and the threshold fixed. The code refuses a second evaluation and logs the first.

Adam was chosen because adaptive steps and momentum both helped in the Stage 2 experiments; SGD was not compared in Stage 3.

## 4 Perceptron and activation findings

With the classical rule and learning rate 0.1, AND and OR both reach zero mistakes in epoch 4. XOR is not linearly separable: over 100 epochs every epoch still made between 3 and 4 mistakes.

**Learning rate** (0.01, 0.1, 0.5, 1.0). From zero weights the rate only rescales the weights, so it should not change predictions; on AND three rates need 6 epochs, and the exception (4 epochs at 0.1) comes from floating-point rounding at the threshold. From random weights the rate matters: 38 epochs at 0.01, 8 at 0.1. On the first two principal components of the training data no rate converges (final error 43.5% to 45.5%). Those components carry little label information: a sigmoid unit reaches 44.9% error against 48.4% for the majority class. On all 30 features the perceptron still does not converge (training error 12.4%, validation accuracy 85.6%), so a linear boundary captures much, but not all, of the structure.

**Activations** (200 two-moons points). A step unit gives a hard 0/1 split and has zero derivative, so gradient descent cannot train it. A sigmoid unit gives a soft, differentiable output between 0 and 1. A linear unit behaves like regression: its outputs range from -0.24 to 1.18, with 40 points outside the label range, so they do not match the labels. Training accuracies (84.0% step, 84.5% sigmoid and linear) are similar because each single unit draws a straight boundary.

## 5 MLP and XOR findings

A [2, 4, 1] sigmoid network (learning rate 0.5, momentum 0.9, 5000 epochs) classifies XOR with 100% accuracy, first at epoch 70, and ends with loss 0.00022. A single-layer model trained identically ends at loss 0.693147 (the natural logarithm of two) with every output at one half, for 50% accuracy: the limit is representational, so more training cannot help. Backpropagation was verified by finite differences on every parameter in the unit tests.

## 6 Optimisation findings

**Hand check.** For a fixed network with two inputs, two hidden units and one output, the forward pass gives output 0.531959 and loss 0.631190; the derivative for the first weight is -0.057208. One update with rate 0.5 lowers the loss to 0.458607. The written-out equations and the NumPy class agree (largest difference 1.1e-16, tolerance 1e-8).

**Momentum** (network [30, 16, 1], batch 64, 100 epochs, rate 0.05, seeds 0-4; mean ± standard deviation):

| setting | final training loss | final validation loss | epochs to training loss 0.2 |
|---|---|---|---|
| momentum 0.0 | 0.180 | 0.186 ± 0.002 | 19 |
| momentum 0.9 | 0.081 | 0.148 ± 0.012 | 2 |

Momentum accumulates consistent gradient directions and moves through the long plateau of plain SGD, at the cost of more variation between seeds.

**Adaptive rate.** RMSProp (base rate 0.01, fixed in advance) ends at training loss 0.044. Its mean best validation loss is 0.134, reached on average at epoch 38.6, against 0.185 for fixed-rate SGD. Afterwards validation loss rises to 0.171 while training loss keeps falling, which is overfitting and motivates early stopping. Each method had one setting, so this is not a general ranking.

## 7 Final model and architecture choice

Of 24 configurations, the lowest validation loss (0.1189) came from hidden layers [64, 32], tanh, dropout 0.2 and learning rate 0.01 (4097 parameters). The next two reached 0.1193 and 0.1204. Repeating the chosen one over three seeds gives validation loss 0.1227 ± 0.0051, accuracy 0.948 ± 0.004 and recall 0.956 ± 0.002. The margin between the top configurations is smaller than this seed spread, so the choice follows the stated rule but is **not** evidence that it is better than its close competitors.

The restored checkpoint is from epoch 14; training stopped at epoch 24. Between them training loss fell from 0.087 to 0.070 while validation loss rose from 0.119 to 0.125 (gap 0.032 to 0.055): mild overfitting, contained by early stopping.

## 8 Test results and threshold

The threshold rule was to maximise F2 on validation, weighting recall because a missed phishing site costs more than a false alarm. It selected 0.248 (validation recall 0.987). The F2 curve is flat around this value, so the exact number is not critical.

| test (878 rows) | threshold 0.5 | threshold 0.248 |
|---|---|---|
| accuracy | 0.921 | 0.907 |
| precision | 0.927 | 0.875 |
| recall | 0.921 | 0.956 |
| F1 | 0.924 | 0.914 |
| ROC-AUC | 0.981 | 0.981 |
| TP / FP / TN / FN | 417 / 33 / 392 / 36 | 433 / 62 / 363 / 20 |

The lower threshold misses 16 fewer phishing sites and raises 29 more false alarms. Test figures are below validation figures (validation accuracy 0.946 at threshold 0.5), as expected when validation data chose the model, stopping epoch and threshold.

## 9 Limitations and improvements

**Errors at threshold 0.5.** Of 69 errors, 36 are missed phishing and 33 are blocked legitimate sites; 13 involve a feature vector that also occurs with the opposite label. Missed phishing sites tend to look trustworthy on `sslfinal_state` (mean 0.83 against -0.39 for all phishing test rows); the most confident misses would not be recovered by the lower threshold. False alarms have weaker anchor evidence (mean `url_of_anchor` 0.03 against 0.37 for legitimate rows).

**Ablation** (validation, one seed). Removing a feature group raised validation loss by 0.118 (address bar), 0.077 (abnormal), 0.025 (domain) and 0.011 (HTML/JavaScript). The seed spread of the full model is about 0.005, so small effects are uncertain.

**Limitations.** There is one split of a small deduplicated set (5849 rows) and no confidence intervals. Features are fixed codes from a static collection, so performance on current attacks is unknown, and strong signals such as certificates can be imitated. The grid is small and probability calibration was not checked. **Improvements:** repeated or nested cross-validation, richer URL, content and reputation features, calibration, a threshold set from measured costs, and monitoring on newer data.

## 10 Conclusion

A from-scratch perceptron solves linearly separable logic but not XOR, and one hidden layer removes that limit. On the phishing data the linear perceptron reached 85.6% validation accuracy, while the small PyTorch MLP reached 0.946. On the single test evaluation the MLP scored accuracy 0.921 and ROC-AUC 0.981; the validation-chosen threshold raises recall to 0.956 when missed attacks matter most.

### Table of sources

Files are in `results/`. `check_report.py` checks the numbers of each section against its files.

| Section | Source files |
|---|---|
| 1 | data_summary.json |
| 2 | data_summary.json, eda.json |
| 3 | data_summary.json, best_config.json, train_history.json, momentum.json |
| 4 | stage2a.json, data_summary.json |
| 5 | stage2b.json |
| 6 | handcheck.json, momentum.json, adaptive.json |
| 7 | best_config.json, grid.csv, train_history.json, learning_curves.json |
| 8 | test_metrics.json, threshold.json, derived.json |
| 9 | error_summary.json, ablation.json, best_config.json, data_summary.json |
| 10 | stage2a.json, threshold.json, test_metrics.json |
