# Iris Flower Classification — CodeAlpha Data Science Internship

A complete, beginner-friendly Machine Learning classification project built for the **CodeAlpha Data Science Internship**. The project analyzes the classic Iris dataset, performs Exploratory Data Analysis (EDA), preprocesses features, trains and compares four Scikit-learn classification algorithms, evaluates their performance, and predicts Iris flower species from new physical measurements.

---

## Problem Statement

Develop a Machine Learning classification model that can accurately identify the species of an Iris flower (**Iris Setosa**, **Iris Versicolor**, or **Iris Virginica**) based on four physical measurements:
- **Sepal Length** (cm)
- **Sepal Width** (cm)
- **Petal Length** (cm)
- **Petal Width** (cm)

---

## Key Features

- Modular Python architecture (`src/data_loader.py`, `src/preprocessing.py`, `src/visualization.py`, `src/model.py`, `main.py`)
- Complete Exploratory Data Analysis (summary statistics, class balance, duplicate & missing value checks)
- Stratified 80:20 train-test split (`random_state=42`) with `StandardScaler` feature normalization
- Training and comparison of 4 classification algorithms:
  1. **Logistic Regression**
  2. **K-Nearest Neighbors (KNN)**
  3. **Decision Tree**
  4. **Random Forest**
- Automatic best-model selection and sample species prediction with confidence probabilities
- 8 publication-quality visualizations saved automatically in `outputs/`

---

## Technologies Used

- **Python 3**
- **Pandas** — Data loading, inspection, and manipulation
- **NumPy** — Numerical operations
- **Matplotlib & Seaborn** — Data visualization and evaluation plots
- **Scikit-learn** — Dataset, preprocessing (`LabelEncoder`, `StandardScaler`), model training, and evaluation metrics

---

## Dataset Details

This project uses the **built-in Iris dataset from Scikit-learn** (`sklearn.datasets.load_iris()`), which is based on the classic UCI Machine Learning Repository Iris dataset. Because it is loaded directly via Scikit-learn, **no external CSV download is required**.

- **Observations:** 150 rows (50 per species)
- **Features:** 4 numerical measurements (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`)
- **Missing Values:** 0
- **Duplicate Rows:** 1 (noted during EDA; all 150 observations are retained for standard 80:20 stratified evaluation)
- **Target Classes:** `Iris Setosa` (0), `Iris Versicolor` (1), `Iris Virginica` (2)

---

## Project Folder Structure

```text
CodeAlpha_IrisFlowerClassification/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── iris_classification.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── visualization.py
│   └── model.py
│
├── outputs/
│   ├── species_distribution.png
│   ├── feature_histograms.png
│   ├── sepal_petal_scatter.png
│   ├── correlation_heatmap.png
│   ├── pairplot.png
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── feature_importance.png
│
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── VIDEO_SCRIPT.md
└── .gitignore
```

---

## Installation Instructions

1. **Clone or download the repository:**
   ```bash
   git clone https://github.com/Himanshuraj10/CodeAlpha_IrisFlowerClassification.git
   cd CodeAlpha_IrisFlowerClassification
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Windows (Command Prompt)
   .venv\Scripts\activate.bat
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Project

Run the complete end-to-end pipeline from the project root:

```bash
python main.py
```

This will:
1. Load and inspect the Iris dataset.
2. Preprocess the data (80:20 stratified split + `StandardScaler`).
3. Train and evaluate all four models on the 30-sample test set.
4. Run sample predictions on new flower measurements.
5. Generate and save all 8 charts to `outputs/`.

---

## Results (Verified Test-Set Execution)

Evaluated on the stratified 20% test split (**30 samples**: 10 per species):

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **93.33%** | **0.9333** | **0.9333** | **0.9333** |
| Decision Tree | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| K-Nearest Neighbors | 93.33% | 0.9444 | 0.9333 | 0.9327 |
| Random Forest | 90.00% | 0.9024 | 0.9000 | 0.8997 |

**Selected Best Model:** **Logistic Regression** (93.33% Test Accuracy, 0.9333 F1-Score).  
All models achieved **100% accuracy on Iris Setosa**, with the only misclassifications occurring between the overlapping *Iris Versicolor* and *Iris Virginica* classes.

---

## Sample Predictions

Using the selected **Logistic Regression** model:

| Sepal Length | Sepal Width | Petal Length | Petal Width | Predicted Species | Confidence |
| :---: | :---: | :---: | :---: | :--- | :---: |
| 5.1 cm | 3.5 cm | 1.4 cm | 0.2 cm | **Iris Setosa** | 98.1% |
| 6.0 cm | 2.7 cm | 4.2 cm | 1.3 cm | **Iris Versicolor** | 89.7% |
| 6.7 cm | 3.1 cm | 5.6 cm | 2.4 cm | **Iris Virginica** | 98.1% |

---

## Visualizations

All charts are generated automatically into `outputs/`:
- `species_distribution.png` — Balanced class counts (50 samples per species)
- `feature_histograms.png` — Feature distributions with KDE curves
- `sepal_petal_scatter.png` — Sepal vs. Petal scatter comparisons
- `correlation_heatmap.png` — Feature correlation matrix
- `pairplot.png` — Pairwise feature relationships across all 4 measurements
- `confusion_matrix.png` — Confusion matrix for Logistic Regression
- `model_comparison.png` — Accuracy, Precision, Recall, and F1-Score across all 4 models
- `feature_importance.png` — Feature importance scores from Random Forest

---

## Learning Outcomes

- Understanding supervised multi-class classification workflows in Scikit-learn
- Performing Exploratory Data Analysis (EDA) with Pandas, Matplotlib, and Seaborn
- Applying `LabelEncoder`, stratified `train_test_split`, and `StandardScaler` without data leakage
- Comparing multiple classifiers using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices
- Writing clean, modular, and reproducible Python code

---

## Author

- **Name:** Himanshuraj10
- **Internship:** CodeAlpha Data Science Internship
- **Course:** B.Tech CSE (AI & ML), 3rd Semester
- **GitHub:** [https://github.com/Himanshuraj10](https://github.com/Himanshuraj10)
