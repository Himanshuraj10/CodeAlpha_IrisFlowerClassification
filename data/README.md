# Dataset Information

## Source

This project uses the **standard Iris Flower Dataset** provided directly by Scikit-learn (`sklearn.datasets.load_iris()`), which is derived from the classic UCI Machine Learning Repository Iris dataset (originally collected by Edgar Anderson and popularized by R. A. Fisher in 1936).

Because the dataset is loaded programmatically via Scikit-learn in `src/data_loader.py`, **no external CSV download is required** to run the project.

## Dataset Summary

- **Total Observations:** 150 rows
- **Input Features (4 numerical columns, measured in centimeters):**
  1. `sepal_length` — Sepal length in cm
  2. `sepal_width` — Sepal width in cm
  3. `petal_length` — Petal length in cm
  4. `petal_width` — Petal width in cm
- **Target Classes (3 balanced species, 50 samples each):**
  - `Iris Setosa` (class `0`)
  - `Iris Versicolor` (class `1`)
  - `Iris Virginica` (class `2`)
