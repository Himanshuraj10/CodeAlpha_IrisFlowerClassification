# PROJECT REPORT

---

## 1. Project Title
**Iris Flower Classification Using Machine Learning**  
*(CodeAlpha Data Science Internship Project)*

---

## 2. Abstract
Flower species identification is a classic multi-class classification problem in pattern recognition and Machine Learning. In this project, we develop an automated classification system capable of identifying three Iris flower species—**Iris Setosa**, **Iris Versicolor**, and **Iris Virginica**—using four physical measurements: sepal length, sepal width, petal length, and petal width. Using Scikit-learn's built-in Iris dataset (150 observations), we perform Exploratory Data Analysis (EDA), apply stratified 80:20 train-test splitting and feature scaling, and train four supervised learning algorithms: **Logistic Regression**, **K-Nearest Neighbors (KNN)**, **Decision Tree**, and **Random Forest**. Evaluated on the 30-sample test set, **Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors** each achieved **93.33% accuracy**, while **Random Forest** achieved **90.00% accuracy**. **Logistic Regression** was selected as the final model based on its 93.33% accuracy and 0.9333 F1-score, and was verified with sample predictions on new flower measurements.

---

## 3. Introduction
Machine Learning enables computers to learn patterns from data and make accurate decisions without being explicitly programmed for every rule. Classification is one of the most fundamental tasks in supervised Machine Learning, where an algorithm learns from labeled training examples to assign new, unseen inputs into predefined categories.

The Iris dataset, introduced by statistician and biologist Ronald Fisher in 1936, is one of the most widely used benchmark datasets for learning classification concepts. Although simple in size, it demonstrates key real-world challenges such as linearly separable classes (*Iris Setosa*) versus overlapping classes (*Iris Versicolor* and *Iris Virginica*).

---

## 4. Problem Statement
Manual identification of Iris species from physical flower measurements is time-consuming and prone to human error when species share overlapping sepal or petal dimensions. The problem is to design and evaluate a Machine Learning model that takes four numerical measurements of an Iris flower and accurately classifies it into one of the three species.

---

## 5. Problem Definition
Given a feature vector $x = [\text{sepal\_length}, \text{sepal\_width}, \text{petal\_length}, \text{petal\_width}] \in \mathbb{R}^4$, the objective is to learn a mapping function $f(x) \rightarrow y$, where $y \in \{\text{Iris Setosa}, \text{Iris Versicolor}, \text{Iris Virginica}\}$, that maximizes classification accuracy and generalization on unseen test samples.

---

## 6. Objectives
1. Understand the structure and properties of the Iris dataset.
2. Perform Exploratory Data Analysis (EDA) using summary statistics and visualizations.
3. Clean and preprocess the dataset (label encoding, stratified splitting, and feature scaling).
4. Visualize relationships between sepal and petal measurements across species.
5. Train and compare four Machine Learning classification algorithms.
6. Evaluate models using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
7. Build a prediction function to classify new flower measurements.
8. Document the workflow cleanly for reproducibility.

---

## 7. Existing System and Proposed System

### Existing System
- Relies on manual botanical inspection or static threshold rules written by humans.
- Difficult to maintain and prone to misclassification when *Iris Versicolor* and *Iris Virginica* measurements overlap.

### Proposed System
- Uses supervised Machine Learning algorithms trained on labeled measurements.
- Automatically learns optimal decision boundaries and generalizes to new measurements.
- Provides instant predictions along with class confidence probabilities and visual evaluation charts.

---

## 8. Dataset Description
The project uses the standard **Iris dataset** from Scikit-learn (`sklearn.datasets.load_iris()`), derived from the UCI Machine Learning Repository:

- **Total Samples:** 150
- **Number of Features:** 4 (all `float64`, measured in centimeters)
  - `sepal_length` (min: 4.3 cm, max: 7.9 cm, mean: 5.8433 cm)
  - `sepal_width` (min: 2.0 cm, max: 4.4 cm, mean: 3.0573 cm)
  - `petal_length` (min: 1.0 cm, max: 6.9 cm, mean: 3.7580 cm)
  - `petal_width` (min: 0.1 cm, max: 2.5 cm, mean: 1.1993 cm)
- **Target Classes:** 3 balanced classes (50 samples each):
  - `Iris Setosa`
  - `Iris Versicolor`
  - `Iris Virginica`
- **Data Quality:** 0 missing values; 1 exact duplicate row (retained to preserve the standard 150-sample benchmark).

---

## 9. Software and Hardware Requirements

### Software Requirements
- **Operating System:** Windows / Linux / macOS
- **Programming Language:** Python 3.10+ (tested on Python 3.14.5)
- **Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
- **Editor / IDE:** VS Code or any Python IDE

### Hardware Requirements
- **Processor:** Dual-core CPU or higher
- **RAM:** 4 GB minimum (8 GB recommended)
- **Storage:** 500 MB free disk space

---

## 10. Technologies Used
- **Python:** Core programming language for modular pipeline development.
- **Pandas:** DataFrame creation, inspection, and summary statistics.
- **NumPy:** Numerical array operations.
- **Matplotlib & Seaborn:** Generating histograms, scatter plots, heatmaps, pairplots, confusion matrices, and comparison charts.
- **Scikit-learn:** Built-in dataset loading, `LabelEncoder`, `train_test_split`, `StandardScaler`, classifiers, and evaluation metrics.

---

## 11. Methodology
The project follows a structured 7-step Machine Learning pipeline implemented in `main.py`:
1. **Data Loading & Inspection:** Load dataset and check shape, types, missing values, and duplicates.
2. **Exploratory Data Analysis (EDA):** Compute summary statistics and plot feature distributions and correlations.
3. **Data Preprocessing:** Encode labels, split 80:20 stratified (`random_state=42`), and scale features.
4. **Model Training:** Train Logistic Regression, KNN, Decision Tree, and Random Forest.
5. **Model Evaluation:** Compare models on the 30-sample test set and select the best model.
6. **Prediction:** Test the selected model on unseen sample measurements.
7. **Visualization Export:** Save all 8 plots in `outputs/`.

---

## 12. Data Preprocessing
1. **Feature-Target Separation:** Separated the 4 numerical measurements (`X`) from the `species` column (`y`).
2. **Label Encoding:** Used `LabelEncoder` to map species names to integers (`Iris Setosa: 0`, `Iris Versicolor: 1`, `Iris Virginica: 2`).
3. **Stratified Train-Test Split:** Used `train_test_split(..., test_size=0.2, stratify=y_encoded, random_state=42)`, yielding **120 training samples** (40 per class) and **30 testing samples** (10 per class).
4. **Feature Scaling:** Fitted `StandardScaler` on the training set only and transformed both training and test sets to prevent data leakage.

---

## 13. Exploratory Data Analysis
Key observations from EDA and generated plots (`outputs/`):
- **Balanced Dataset:** Each species has exactly 50 samples (`species_distribution.png`).
- **Strong Petal Separability:** `sepal_petal_scatter.png` and `pairplot.png` show that *Iris Setosa* is completely separated from the other two species by petal length and petal width, while *Iris Versicolor* and *Iris Virginica* have slight overlap.
- **Feature Correlations:** `correlation_heatmap.png` shows a very strong positive correlation between `petal_length` and `petal_width`, and strong positive correlations between `sepal_length` and petal dimensions.

---

## 14. Machine Learning Algorithms
1. **Logistic Regression:** A linear classification model that estimates class probabilities using the logistic/softmax function and finds linear decision boundaries between classes.
2. **K-Nearest Neighbors (KNN):** An instance-based, non-parametric algorithm that classifies a new sample by majority vote among its $k$ closest neighbors ($k=5$) in feature space.
3. **Decision Tree:** A tree-structured classifier that recursively splits data based on feature thresholds (using Gini impurity) to form interpretable decision rules.
4. **Random Forest:** An ensemble learning algorithm that builds multiple Decision Trees on random subsets of data and features (`n_estimators=100`) and combines their predictions by majority vote.

---

## 15. Model Training and Testing
All four models were trained on the 120 scaled training samples (`X_train_scaled`, `y_train`) with `random_state=42` where applicable, and evaluated on the 30 unseen test samples (`X_test_scaled`, `y_test`).

---

## 16. Performance Evaluation
Test-set evaluation results (30 samples):

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **93.33%** | **0.9333** | **0.9333** | **0.9333** |
| Decision Tree | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| K-Nearest Neighbors | 93.33% | 0.9444 | 0.9333 | 0.9327 |
| Random Forest | 90.00% | 0.9024 | 0.9000 | 0.8997 |

Confusion Matrix for **Logistic Regression** (Selected Best Model):
```text
[[10  0  0]
 [ 0  9  1]
 [ 0  1  9]]
```

---

## 17. Results and Discussion
- **Iris Setosa** achieved **100% precision, recall, and F1-score** across all four models because its petal measurements are distinctly smaller.
- The few misclassifications occurred exclusively between **Iris Versicolor** and **Iris Virginica** due to natural overlap in their petal and sepal dimensions.
- **Logistic Regression** achieved **93.33% accuracy** and **0.9333 F1-score** (28 out of 30 test samples classified correctly), matching Decision Tree and outperforming Random Forest (90.00%) on this specific split.
- Sample prediction tests confirmed accurate classification:
  - `[5.1, 3.5, 1.4, 0.2]` → **Iris Setosa** (98.1% confidence)
  - `[6.0, 2.7, 4.2, 1.3]` → **Iris Versicolor** (89.7% confidence)
  - `[6.7, 3.1, 5.6, 2.4]` → **Iris Virginica** (98.1% confidence)

---

## 18. Applications
- Automated botanical species identification in agriculture and forestry
- Educational benchmark for teaching supervised classification
- Rapid field classification tools when integrated into mobile or web apps

---

## 19. Limitations
- Small dataset size (150 samples total, 30 test samples), which makes accuracy sensitive to single-sample changes (1 sample = 3.33%).
- Limited to only 3 Iris species and 4 basic morphological measurements.
- Does not account for environmental variations or damaged petals.

---

## 20. Future Scope
- Apply **k-fold cross-validation** and **hyperparameter tuning** (GridSearchCV) for more robust model selection.
- Deploy the trained model using a **Streamlit** or **FastAPI** web interface for interactive predictions.
- Expand to larger botanical datasets or image-based flower classification using Deep Learning (CNNs).

---

## 21. Conclusion
The Iris Flower Classification project successfully demonstrates the complete Machine Learning lifecycle—from data loading and EDA to preprocessing, multi-model comparison, evaluation, and prediction. **Logistic Regression** achieved **93.33% test accuracy** and reliably predicted unseen flower species, fulfilling all objectives of the CodeAlpha Data Science Internship task.

---

## 22. References
1. Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems*. Annals of Eugenics, 7(2), 179–188.
2. Scikit-learn Documentation: [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)
3. Pandas Documentation: [https://pandas.pydata.org/docs/](https://pandas.pydata.org/docs/)
4. Seaborn Documentation: [https://seaborn.pydata.org/](https://seaborn.pydata.org/)
5. Matplotlib Documentation: [https://matplotlib.org/](https://matplotlib.org/)
