"""Data loading and initial inspection utilities for the Iris dataset."""

import pandas as pd
from sklearn.datasets import load_iris


FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

SPECIES_NAME_MAP = {
    "setosa": "Iris Setosa",
    "versicolor": "Iris Versicolor",
    "virginica": "Iris Virginica",
}


def load_iris_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load the Scikit-learn Iris dataset as a clean pandas DataFrame.

    Returns:
        Tuple containing:
            - df: DataFrame with 4 numerical features, species_id, and species name.
            - feature_names: List of feature column names.
            - class_names: List of human-readable species names.
    """
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # Rename columns to clean snake_case identifiers
    df.columns = FEATURE_COLUMNS + ["species_id"]

    target_names = [SPECIES_NAME_MAP.get(name, name) for name in iris.target_names]
    df["species"] = df["species_id"].map(lambda idx: target_names[idx])

    return df, FEATURE_COLUMNS, target_names


def inspect_data(df: pd.DataFrame) -> dict:
    """Print dataset overview, quality checks, and summary statistics.

    Args:
        df: Iris DataFrame.

    Returns:
        Dictionary with basic dataset inspection metrics.
    """
    print("=" * 60)
    print("STEP 1: DATA LOADING & INSPECTION")
    print("=" * 60)

    print("\nFirst 5 rows:")
    print(df.head())

    print(f"\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumns and data types:")
    print(df.dtypes)

    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())
    print("\nMissing values per column:")
    print(missing_counts)

    duplicate_count = int(df.duplicated().sum())
    print(f"\nDuplicate rows: {duplicate_count}")

    print("\nClass distribution:")
    print(df["species"].value_counts())

    print("\n" + "=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS (SUMMARY STATISTICS)")
    print("=" * 60)

    stats = df[FEATURE_COLUMNS].agg(["mean", "median", "min", "max", "std"]).T
    print("\nFeature summary statistics (cm):")
    print(stats.round(4))

    return {
        "shape": df.shape,
        "missing_total": total_missing,
        "duplicate_count": duplicate_count,
        "stats": stats,
    }
