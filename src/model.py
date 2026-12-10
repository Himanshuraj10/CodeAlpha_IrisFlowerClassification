"""Model training, evaluation, selection, and prediction utilities."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ModelEvaluation:
    """Evaluation artifacts for a single trained classifier."""

    name: str
    model: object
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray
    classification_report: str


def build_models(random_state: int = 42) -> dict[str, object]:
    """Instantiate the four classification algorithms for comparison."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=random_state),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
    }


def train_and_evaluate(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, ModelEvaluation], str]:
    """Train all 4 classifiers, evaluate on test split, and select the best model.

    Returns:
        Tuple of:
            - results_df: Comparison table sorted by Accuracy and F1-Score.
            - evaluations: Dictionary mapping model name to ModelEvaluation.
            - best_model_name: Name of the top-performing model.
    """
    print("\n" + "=" * 60)
    print("STEP 4 & 5: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    models = build_models(random_state=random_state)
    evaluations: dict[str, ModelEvaluation] = {}
    rows = []

    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted"))
        rec = float(recall_score(y_test, y_pred, average="weighted"))
        f1 = float(f1_score(y_test, y_pred, average="weighted"))
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=class_names)

        evaluations[name] = ModelEvaluation(
            name=name,
            model=clf,
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1=f1,
            confusion_matrix=cm,
            classification_report=report,
        )

        rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-Score": f1,
            }
        )

        print(f"\n--- {name} ---")
        print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-Score : {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(report)

    results_df = pd.DataFrame(rows).sort_values(
        by=["Accuracy", "F1-Score"], ascending=[False, False]
    ).reset_index(drop=True)

    # Prefer Random Forest on exact tie since it provides feature importances and ensemble robustness
    top_acc = results_df.loc[0, "Accuracy"]
    tied_top = results_df[results_df["Accuracy"] == top_acc]["Model"].tolist()
    best_model_name = "Random Forest" if "Random Forest" in tied_top else tied_top[0]

    print("\nModel Comparison Summary:")
    print(results_df.to_string(index=False))
    print(f"\nSelected Best Model: {best_model_name} (Test Accuracy: {evaluations[best_model_name].accuracy * 100:.2f}%)")

    return results_df, evaluations, best_model_name


def predict_species(
    model,
    scaler,
    label_encoder,
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
    feature_names: list[str],
) -> tuple[str, dict[str, float]]:
    """Predict the Iris species for a single flower measurement.

    Args:
        model: Trained Scikit-learn classifier.
        scaler: Fitted StandardScaler.
        label_encoder: Fitted LabelEncoder.
        sepal_length: Sepal length in cm.
        sepal_width: Sepal width in cm.
        petal_length: Petal length in cm.
        petal_width: Petal width in cm.
        feature_names: Ordered feature names matching training data.

    Returns:
        Tuple of (predicted_species_name, class_probabilities_dict).
    """
    sample_df = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=feature_names,
    )
    sample_scaled = scaler.transform(sample_df)
    pred_idx = int(model.predict(sample_scaled)[0])
    predicted_species = str(label_encoder.inverse_transform([pred_idx])[0])

    probabilities: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample_scaled)[0]
        probabilities = {
            str(cls_name): float(prob)
            for cls_name, prob in zip(label_encoder.classes_, probs)
        }

    return predicted_species, probabilities
