"""Data preprocessing utilities: encoding, stratified split, and feature scaling."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class PreprocessedData:
    """Container for train/test splits and fitted preprocessing transformers."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    label_encoder: LabelEncoder
    feature_names: list[str]
    class_names: list[str]


def preprocess_data(
    df: pd.DataFrame,
    feature_names: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreprocessedData:
    """Separate features/target, encode labels, split 80:20 stratified, and scale features.

    Args:
        df: Input Iris DataFrame.
        feature_names: List of numerical feature column names.
        test_size: Fraction of dataset reserved for testing (default 0.2).
        random_state: Random seed for reproducibility (default 42).

    Returns:
        PreprocessedData dataclass with raw/scaled splits and fitted transformers.
    """
    print("\n" + "=" * 60)
    print("STEP 3: DATA PREPROCESSING")
    print("=" * 60)

    X = df[feature_names].copy()
    y = df["species"].copy()

    # Encode string species labels into integer IDs (0, 1, 2)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = list(label_encoder.classes_)

    # 80:20 stratified split to preserve class balance in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        stratify=y_encoded,
        random_state=random_state,
    )

    # Fit StandardScaler only on training data to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Features shape: {X.shape}")
    print(f"Training set:   {X_train.shape[0]} samples ({100 * (1 - test_size):.0f}%)")
    print(f"Testing set:    {X_test.shape[0]} samples ({100 * test_size:.0f}%)")
    print(f"Encoded classes: {dict(zip(class_names, range(len(class_names))))}")

    return PreprocessedData(
        X_train=X_train,
        X_test=X_test,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        label_encoder=label_encoder,
        feature_names=feature_names,
        class_names=class_names,
    )
