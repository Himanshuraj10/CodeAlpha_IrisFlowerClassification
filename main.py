"""Main entry point for the CodeAlpha Iris Flower Classification project."""

from pathlib import Path

from src.data_loader import inspect_data, load_iris_data
from src.model import predict_species, train_and_evaluate
from src.preprocessing import preprocess_data
from src.visualization import (
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_histograms,
    plot_model_comparison,
    plot_pairplot,
    plot_scatter_comparison,
    plot_species_distribution,
)


def main() -> None:
    """Run the complete end-to-end Iris classification pipeline."""
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "outputs"

    # Step 1 & 2: Load and inspect dataset
    df, feature_names, _ = load_iris_data()
    inspect_data(df)

    # Step 3: Preprocess data (80:20 stratified split, label encoding, scaling)
    data = preprocess_data(df, feature_names, test_size=0.2, random_state=42)

    # Step 4 & 5: Train and evaluate 4 classification algorithms
    results_df, evaluations, best_model_name = train_and_evaluate(
        X_train_scaled=data.X_train_scaled,
        X_test_scaled=data.X_test_scaled,
        y_train=data.y_train,
        y_test=data.y_test,
        class_names=data.class_names,
        random_state=42,
    )
    best_eval = evaluations[best_model_name]

    # Step 6: Test predictions on new flower measurements
    print("\n" + "=" * 60)
    print("STEP 6: SAMPLE PREDICTIONS ON NEW MEASUREMENTS")
    print("=" * 60)

    sample_inputs = [
        (5.1, 3.5, 1.4, 0.2),  # Typical Iris Setosa
        (6.0, 2.7, 4.2, 1.3),  # Typical Iris Versicolor
        (6.7, 3.1, 5.6, 2.4),  # Typical Iris Virginica
    ]

    for sl, sw, pl, pw in sample_inputs:
        species, probs = predict_species(
            model=best_eval.model,
            scaler=data.scaler,
            label_encoder=data.label_encoder,
            sepal_length=sl,
            sepal_width=sw,
            petal_length=pl,
            petal_width=pw,
            feature_names=data.feature_names,
        )
        prob_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in probs.items())
        print(
            f"Input [SL={sl}, SW={sw}, PL={pl}, PW={pw}] -> "
            f"Predicted: {species} | Confidence: ({prob_str})"
        )

    # Step 7: Generate and save all visualizations
    print("\n" + "=" * 60)
    print("STEP 7: GENERATING VISUALIZATIONS")
    print("=" * 60)

    saved_paths = [
        plot_species_distribution(df, output_dir),
        plot_histograms(df, feature_names, output_dir),
        plot_scatter_comparison(df, output_dir),
        plot_correlation_heatmap(df, feature_names, output_dir),
        plot_pairplot(df, feature_names, output_dir),
        plot_confusion_matrix(best_eval.confusion_matrix, data.class_names, best_model_name, output_dir),
        plot_model_comparison(results_df, output_dir),
    ]

    # Use Random Forest for feature importance if best model doesn't expose feature_importances_
    fi_model = (
        best_eval.model
        if hasattr(best_eval.model, "feature_importances_")
        else evaluations["Random Forest"].model
    )
    fi_name = (
        best_model_name
        if hasattr(best_eval.model, "feature_importances_")
        else "Random Forest"
    )
    fi_path = plot_feature_importance(fi_model, feature_names, fi_name, output_dir)
    if fi_path:
        saved_paths.append(fi_path)

    for p in saved_paths:
        print(f"Saved: {p.relative_to(project_root)}")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
