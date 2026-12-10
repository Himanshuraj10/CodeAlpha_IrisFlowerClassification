"""Visualization utilities for EDA and model evaluation."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", palette="deep")

FEATURE_LABELS = {
    "sepal_length": "Sepal Length (cm)",
    "sepal_width": "Sepal Width (cm)",
    "petal_length": "Petal Length (cm)",
    "petal_width": "Petal Width (cm)",
}


def _ensure_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_species_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot and save the class distribution bar chart."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["species"].value_counts()
    colors = sns.color_palette("deep", n_colors=len(counts))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.88)

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_title("Iris Species Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Species", fontsize=11)
    ax.set_ylabel("Number of Samples", fontsize=11)
    ax.set_ylim(0, max(counts.values) + 8)
    plt.tight_layout()

    path = output_dir / "species_distribution.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_histograms(df: pd.DataFrame, feature_names: list[str], output_dir: Path) -> Path:
    """Plot and save 2x2 histograms with KDE for all four features."""
    _ensure_dir(output_dir)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.ravel()

    for ax, col in zip(axes, feature_names):
        sns.histplot(data=df, x=col, hue="species", kde=True, ax=ax, element="step", alpha=0.45)
        ax.set_title(f"Distribution of {FEATURE_LABELS[col]}", fontsize=11, fontweight="bold")
        ax.set_xlabel(FEATURE_LABELS[col])
        ax.set_ylabel("Count")

    fig.suptitle("Iris Feature Distributions by Species", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = output_dir / "feature_histograms.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_scatter_comparison(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot and save side-by-side scatter plots for Sepal and Petal dimensions."""
    _ensure_dir(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.scatterplot(
        data=df,
        x="sepal_length",
        y="sepal_width",
        hue="species",
        style="species",
        s=75,
        ax=axes[0],
    )
    axes[0].set_title("Sepal Length vs Sepal Width", fontsize=12, fontweight="bold")
    axes[0].set_xlabel(FEATURE_LABELS["sepal_length"])
    axes[0].set_ylabel(FEATURE_LABELS["sepal_width"])

    sns.scatterplot(
        data=df,
        x="petal_length",
        y="petal_width",
        hue="species",
        style="species",
        s=75,
        ax=axes[1],
    )
    axes[1].set_title("Petal Length vs Petal Width", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(FEATURE_LABELS["petal_length"])
    axes[1].set_ylabel(FEATURE_LABELS["petal_width"])

    fig.suptitle("Feature Comparison Across Iris Species", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = output_dir / "sepal_petal_scatter.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, feature_names: list[str], output_dir: Path) -> Path:
    """Plot and save correlation heatmap of numerical features."""
    _ensure_dir(output_dir)
    corr = df[feature_names].corr()
    readable_labels = [FEATURE_LABELS[c].replace(" (cm)", "") for c in feature_names]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        xticklabels=readable_labels,
        yticklabels=readable_labels,
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()

    path = output_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_pairplot(df: pd.DataFrame, feature_names: list[str], output_dir: Path) -> Path:
    """Plot and save Seaborn pairplot across all four features."""
    _ensure_dir(output_dir)
    plot_df = df[feature_names + ["species"]].rename(columns=FEATURE_LABELS)
    grid = sns.pairplot(plot_df, hue="species", diag_kind="kde", corner=False, height=2.4)
    grid.figure.suptitle("Pairplot of Iris Measurements by Species", y=1.02, fontsize=14, fontweight="bold")

    path = output_dir / "pairplot.png"
    grid.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(grid.figure)
    return path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    model_name: str,
    output_dir: Path,
) -> Path:
    """Plot and save confusion matrix heatmap for the selected best model."""
    _ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Species", fontsize=11)
    ax.set_ylabel("Actual Species", fontsize=11)
    plt.tight_layout()

    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot and save bar chart comparing Accuracy and F1-Score across models."""
    _ensure_dir(output_dir)
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Classification Model Performance Comparison", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Algorithm", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.12)
    plt.xticks(rotation=10)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()

    path = output_dir / "model_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_feature_importance(
    model,
    feature_names: list[str],
    model_name: str,
    output_dir: Path,
) -> Path | None:
    """Plot and save feature importance chart for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        return None

    _ensure_dir(output_dir)
    importances = model.feature_importances_
    readable = [FEATURE_LABELS[f].replace(" (cm)", "") for f in feature_names]
    imp_df = pd.DataFrame({"Feature": readable, "Importance": importances}).sort_values(
        "Importance", ascending=True
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(imp_df["Feature"], imp_df["Importance"], color="teal", edgecolor="black", alpha=0.85)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2, f"{width:.3f}", va="center")

    ax.set_title(f"Feature Importance ({model_name})", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_xlim(0, max(importances) + 0.12)
    plt.tight_layout()

    path = output_dir / "feature_importance.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
