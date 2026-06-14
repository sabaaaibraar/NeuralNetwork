"""
Run the full tutorial pipeline and save all figures.
Execute from project root: python run_tutorial.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from helper_functions import (
    RANDOM_SEED,
    build_mlp,
    download_dataset,
    ensure_figures_dir,
    evaluate_regression,
    get_raw_split,
    load_wine_data,
    plot_architecture,
    plot_correlation_heatmap,
    plot_loss_curve,
    plot_model_comparison,
    plot_predicted_vs_actual,
    prepare_data,
    set_plot_style,
    train_model,
    train_random_forest,
)
from sklearn.model_selection import train_test_split

set_plot_style()
FIGURES_DIR = ensure_figures_dir(PROJECT_ROOT / "figures")
DATA_DIR = PROJECT_ROOT / "data"

print("Loading data...")
csv_path = download_dataset(DATA_DIR)
df = load_wine_data(csv_path)
print(f"Dataset shape: {df.shape}")

plot_correlation_heatmap(df, FIGURES_DIR / "correlation_heatmap.png")

print("Preparing data...")
X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
X_train_raw, X_test_raw, _, _, _ = get_raw_split(df)

print("Building and training model...")
model = build_mlp(X_train.shape[1])
plot_architecture(model, FIGURES_DIR / "neural_network_architecture.png")

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=RANDOM_SEED
)
history = train_model(model, X_tr, y_tr, X_val, y_val, epochs=100, verbose=0)
plot_loss_curve(history, FIGURES_DIR / "loss_curve.png")

print("Evaluating neural network...")
y_pred = model.predict(X_test, verbose=0)
metrics_nn = evaluate_regression(y_test, y_pred)
print(
    f"NN — RMSE: {metrics_nn['RMSE']:.4f}, "
    f"MAE: {metrics_nn['MAE']:.4f}, R2: {metrics_nn['R2']:.4f}"
)
plot_predicted_vs_actual(y_test, y_pred, FIGURES_DIR / "predicted_vs_actual.png")

print("Training Random Forest baseline...")
rf_model = train_random_forest(X_train_raw, y_train)
y_pred_rf = rf_model.predict(X_test_raw)
metrics_rf = evaluate_regression(y_test, y_pred_rf)
print(
    f"RF — RMSE: {metrics_rf['RMSE']:.4f}, "
    f"MAE: {metrics_rf['MAE']:.4f}, R2: {metrics_rf['R2']:.4f}"
)
comparison_df = plot_model_comparison(
    metrics_nn, metrics_rf, FIGURES_DIR / "model_comparison.png"
)
print("\nModel comparison:")
print(comparison_df.to_string(index=False))

print("Computing SHAP values...")
background = X_train[: min(100, len(X_train))]
explainer = shap.GradientExplainer(model, background)
X_shap = X_test[: min(200, len(X_test))]
shap_values = explainer.shap_values(X_shap)
if isinstance(shap_values, list):
    shap_values = shap_values[0]
shap_values = np.squeeze(shap_values)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False)
plt.title("SHAP Summary Plot: Feature Impact on Wine Quality Predictions", fontsize=14, pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

plt.figure(figsize=(10, 6))
shap.summary_plot(
    shap_values, X_shap, feature_names=feature_names, plot_type="bar", show=False
)
plt.title("SHAP Bar Plot: Mean |SHAP| Feature Importance", fontsize=14, pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_bar.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

expected_value = float(np.mean(model.predict(background, verbose=0)))
sample_idx = 0
explanation = shap.Explanation(
    values=shap_values[sample_idx],
    base_values=expected_value,
    data=X_shap[sample_idx],
    feature_names=feature_names,
)
plt.figure(figsize=(10, 6))
shap.plots.waterfall(explanation, max_display=11, show=False)
plt.title(f"SHAP Waterfall: Sample #{sample_idx}", fontsize=13, pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_waterfall.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()

print("Generating SHAP dependence plot for alcohol...")
plt.figure(figsize=(8, 5))
shap.dependence_plot(
    "alcohol",
    shap_values,
    X_shap,
    feature_names=feature_names,
    show=False,
)
plt.title("SHAP Dependence Plot: Alcohol", fontsize=14, pad=15)
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "shap_dependence_alcohol.png", dpi=150, bbox_inches="tight", facecolor="white"
)
plt.close()

print(f"All figures saved to {FIGURES_DIR}")
print("Done.")
