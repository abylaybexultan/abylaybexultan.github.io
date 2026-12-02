# Banknote Authentication Classification

This individual coursework classifies banknote records using four statistics (variance, skewness, curtosis, entropy) computed from wavelet-transformed images. The target is the recorded binary class label. The dataset contains 1,372 records and is supplied locally, so the notebook runs without credentials or a network connection.

The notebook explores feature distributions, checks data quality, uses a stratified 80/20 split, and compares logistic regression, K-nearest neighbors, a decision tree, and a random forest. Scaling is fitted only on the training data through pipelines. It reports precision, recall, F1, and confusion matrices. Labels are left as recorded because different mirrors describe the class labels inconsistently.

- `analysis.ipynb`: full analysis and model comparison.
- `banknote_authentication.csv`: local copy of the dataset.
- `confusion-matrix.png`: logistic regression held-out confusion matrix.
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/267/banknote+authentication).

Install the packages in `requirements.txt`, then open and run all notebook cells.
