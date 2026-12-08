# Predictive Modeling Using Machine Learning

Supervised binary classification pipeline in Python comparing Logistic Regression, Decision Tree, and Random Forest models on the Breast Cancer Wisconsin (Diagnostic) dataset from `scikit-learn`.

## Features

- Loads the built-in Breast Cancer Wisconsin dataset (`569` samples, `30` numeric features, `0` missing values; `357` benign, `212` malignant) with no external data download required.
- Splits data using a stratified 80/20 train/test split (`455` training samples, `114` test samples, `random_state=42`).
- Trains and evaluates three classifiers:
  - **Logistic Regression** (`StandardScaler` + `LogisticRegression(max_iter=1000)` pipeline)
  - **Decision Tree** (`DecisionTreeClassifier(max_depth=4, random_state=42)`)
  - **Random Forest** (`RandomForestClassifier(n_estimators=200, random_state=42)`)
- Computes test Accuracy, Precision, Recall, F1-Score, ROC-AUC, 5-fold cross-validation accuracy, and per-class classification reports.
- Saves comparison metrics to `outputs/model_comparison.csv` and generates four evaluation charts in `outputs/`.

## Tech Stack

- **Language:** Python 3.10+ (verified on Python 3.12.10)
- **Libraries:** `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

## Prerequisites

- Python 3.10 or newer
- `pip`

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/pandixdev-n/Predictive-Modeling-Using-Machine-Learning.git
   cd Predictive-Modeling-Using-Machine-Learning
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Configuration

`predictive_modeling.py` sets `matplotlib.use("Agg")` for headless chart rendering. If you run the code interactively inside Jupyter or Google Colab, remove or comment out that line.

## Usage

Run the modeling and evaluation script:

```bash
python predictive_modeling.py
```

The script prints dataset summary statistics, per-model classification reports, and the model comparison table to stdout, and writes all CSV and PNG outputs into `outputs/`.

## Model Comparison & Visualizations

Results generated on the 80/20 stratified test split (`outputs/model_comparison.csv`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV Acc |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 | 0.9807 |
| Random Forest | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9931 | 0.9578 |
| Decision Tree | 0.9386 | 0.9577 | 0.9444 | 0.9510 | 0.9342 | 0.9209 |

### Confusion Matrices

![Confusion Matrices](outputs/confusion_matrices.png)

### ROC Curves

![ROC Curves](outputs/roc_curves.png)

### Test Accuracy Comparison

![Model Accuracy Comparison](outputs/accuracy_comparison.png)

### Random Forest Top 10 Feature Importances

![Random Forest Top 10 Important Features](outputs/feature_importance.png)

## Project Structure

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── predictive_modeling.py
├── requirements.txt
└── outputs/
    ├── accuracy_comparison.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── model_comparison.csv
    └── roc_curves.png
```

## Testing

No automated unit test suite is included. End-to-end verification is performed by installing `requirements.txt` and running `python predictive_modeling.py` to regenerate `outputs/model_comparison.csv` and the four PNG charts.

## Limitations

- Evaluates only the built-in `scikit-learn` Breast Cancer Wisconsin dataset with fixed hyperparameters and no CLI flags or external CSV input support.
- Contains no automated unit tests or CI workflow.

## Contributing

Contributions are welcome. Open an issue or submit a pull request with clear descriptions of any proposed changes.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
