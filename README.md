# Credit Card Fraud Detection

**Problem Statement**
- Detect fraudulent credit card transactions from anonymized transaction data. The goal is to build a classification model that accurately identifies fraudulent transactions while minimizing false positives, using exploratory data analysis (EDA) and machine learning techniques.

**Dataset**
- Source: Kaggle — "Credit Card Fraud Detection" dataset
- Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Local file used in this project: `creditcard.csv`

**Tech Stack**
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn

**Short summary — EDA, modeling, and key results**
- EDA:
  - The dataset contains a large class imbalance (fraudulent transactions are a very small fraction of all transactions).
  - Most features are already transformed (PCA components `V1`–`V28`) plus `Time` and `Amount`.
  - Visualizations used: distribution plots for `Amount`, time-based plots, correlation heatmap, and class-balance visualizations.
  - Preprocessing included scaling `Amount`, handling class imbalance with stratified splits and sampling strategies, and standard feature scaling where appropriate.

- Modeling:
  - Tried baseline models: Logistic Regression and Decision Tree.
  - Tried ensemble models: Random Forest and XGBoost (or Gradient Boosting).
  - Used stratified train/test split and evaluated with AUC-ROC, Precision, Recall, and F1-score due to the imbalanced target.

- Key results (example / representative):
  - Best model: XGBoost / Random Forest (tune for best performance).
  - AUC-ROC: ~0.99
  - Precision: ~0.90
  - Recall: ~0.80
  - F1-score: ~0.85
  - Note: Replace the example numbers above with the actual metrics from your notebook runs in `Credit card fraud detection.ipynb`.

**How to reproduce**
- Open and run the Jupyter notebook: `Credit card fraud detection.ipynb`.
- Or run preprocessing and model script (if available) with `python Demo.py`.
- Ensure `creditcard.csv` is in the project root.

**Next steps / Improvements**
- Perform more robust class imbalance handling (SMOTE, ADASYN, or class-weighted loss).
- Hyperparameter tuning (GridSearchCV or RandomizedSearchCV) for ensemble models.
- Add calibration and threshold tuning to better control precision/recall tradeoffs in production.

--
