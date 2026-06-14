"""
Helper functions for the Wine Quality SHAP tutorial.
Provides data loading, model building, evaluation, and plotting utilities.
"""

import os
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

CB_COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/"
    "winequality-red.csv"
)


def get_project_root() -> Path:
    """Return the project root directory (parent of src/)."""
    return Path(__file__).resolve().parent.parent


def download_dataset(data_dir: Path | None = None) -> Path:
    """
    Download the UCI Wine Quality (red) dataset if not already present.

    Parameters
    ----------
    data_dir : Path, optional
        Directory to save the CSV file. Defaults to project data/ folder.

    Returns
    -------
    Path
        Path to the downloaded CSV file.

    Raises
    ------
    urllib.error.URLError
        If the download fails.
    """
    if data_dir is None:
        data_dir = get_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "winequality-red.csv"

    if not csv_path.exists():
        print(f"Downloading dataset to {csv_path}...")
        try:
            urllib.request.urlretrieve(DATA_URL, csv_path)
            print("Download complete.")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download dataset from {DATA_URL}"
            ) from exc
    else:
        print(f"Dataset already exists at {csv_path}")

    return csv_path


def load_wine_data(csv_path: Path | None = None) -> pd.DataFrame:
    """
    Load the wine quality dataset into a DataFrame.

    Parameters
    ----------
    csv_path : Path, optional
        Path to CSV. If None, downloads automatically.

    Returns
    -------
    pd.DataFrame
        Wine quality data with semicolon separator.
    """
    if csv_path is None:
        csv_path = download_dataset()
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path, sep=";")
    return df


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
):
    """
    Split features/target and scale for neural network training.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, scaler, feature_names
    """
    feature_names = [c for c in df.columns if c != "quality"]
    X = df[feature_names].values
    y = df["quality"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def build_mlp(input_dim: int) -> keras.Model:
    """
    Build a multi-layer perceptron for wine quality regression.

    Architecture: Input -> Dense(64, relu) -> Dense(32, relu) -> Output(1)
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", name="hidden_64"),
            layers.Dense(32, activation="relu", name="hidden_32"),
            layers.Dense(1, name="output"),
        ],
        name="wine_quality_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def train_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 15,
    verbose: int = 0,
):
    """
    Train the MLP with early stopping on validation loss.

    Returns
    -------
    keras.callbacks.History
    """
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        )
    ]
    validation_data = (X_val, y_val) if X_val is not None else None

    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    return history


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, and R² for regression predictions."""
    y_pred_flat = np.ravel(y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_flat)))
    mae = float(mean_absolute_error(y_true, y_pred_flat))
    r2 = float(r2_score(y_true, y_pred_flat))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def get_raw_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
):
    """
    Return unscaled train/test split matching prepare_data indices.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, feature_names
    """
    feature_names = [c for c in df.columns if c != "quality"]
    X = df[feature_names].values
    y = df["quality"].values
    return (*train_test_split(X, y, test_size=test_size, random_state=random_state), feature_names)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = RANDOM_SEED,
    n_estimators: int = 100,
) -> RandomForestRegressor:
    """Train a Random Forest regressor baseline on unscaled features."""
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def build_comparison_table(metrics_nn: dict, metrics_rf: dict) -> pd.DataFrame:
    """Build a side-by-side metrics table for NN and Random Forest."""
    return pd.DataFrame(
        {
            "Model": ["Neural Network", "Random Forest"],
            "RMSE": [metrics_nn["RMSE"], metrics_rf["RMSE"]],
            "MAE": [metrics_nn["MAE"], metrics_rf["MAE"]],
            "R²": [metrics_nn["R2"], metrics_rf["R2"]],
        }
    )


def plot_model_comparison(
    metrics_nn: dict,
    metrics_rf: dict,
    save_path: Path,
) -> pd.DataFrame:
    """Grouped bar chart comparing regression metrics across models."""
    comparison = build_comparison_table(metrics_nn, metrics_rf)
    metric_cols = ["RMSE", "MAE", "R²"]
    x = np.arange(len(metric_cols))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    nn_vals = [comparison.loc[0, c] for c in metric_cols]
    rf_vals = [comparison.loc[1, c] for c in metric_cols]

    ax.bar(x - width / 2, nn_vals, width, label="Neural Network", color=CB_COLORS["blue"])
    ax.bar(x + width / 2, rf_vals, width, label="Random Forest", color=CB_COLORS["orange"])

    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, fontsize=12)
    ax.set_ylabel("Score (lower is better for RMSE/MAE)", fontsize=12)
    ax.set_title("Model Comparison: Neural Network vs Random Forest", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)

    for i, val in enumerate(nn_vals):
        ax.text(i - width / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    for i, val in enumerate(rf_vals):
        ax.text(i + width / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return comparison


def ensure_figures_dir(figures_dir: Path | None = None) -> Path:
    """Create figures directory if it does not exist."""
    if figures_dir is None:
        figures_dir = get_project_root() / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def plot_architecture(model: keras.Model, save_path: Path) -> None:
    """Save a schematic diagram of the neural network architecture."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    layers_info = [
        ("Input\n(11 features)", CB_COLORS["grey"]),
        ("Dense(64)\nReLU", CB_COLORS["blue"]),
        ("Dense(32)\nReLU", CB_COLORS["orange"]),
        ("Output\n(quality)", CB_COLORS["green"]),
    ]
    x_positions = np.linspace(0.1, 0.9, len(layers_info))

    for i, (label, color) in enumerate(layers_info):
        rect = plt.Rectangle(
            (x_positions[i] - 0.06, 0.35),
            0.12,
            0.3,
            facecolor=color,
            edgecolor="black",
            linewidth=1.5,
            alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(
            x_positions[i],
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white" if color != CB_COLORS["grey"] else "black",
        )
        if i < len(layers_info) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - 0.06, 0.5),
                xytext=(x_positions[i] + 0.06, 0.5),
                arrowprops=dict(arrowstyle="->", color="black", lw=2),
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(
        "Neural Network Architecture for Wine Quality Prediction",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_loss_curve(history, save_path: Path) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history.history["loss"]) + 1)
    ax.plot(epochs, history.history["loss"], color=CB_COLORS["blue"], lw=2, label="Training loss")
    if "val_loss" in history.history:
        ax.plot(
            epochs,
            history.history["val_loss"],
            color=CB_COLORS["orange"],
            lw=2,
            label="Validation loss",
        )
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Mean Squared Error", fontsize=12)
    ax.set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_predicted_vs_actual(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: Path
) -> None:
    """Scatter plot of predicted vs actual wine quality scores."""
    fig, ax = plt.subplots(figsize=(7, 7))
    y_pred_flat = np.ravel(y_pred)
    ax.scatter(
        y_true,
        y_pred_flat,
        alpha=0.6,
        color=CB_COLORS["blue"],
        edgecolors="white",
        linewidth=0.5,
        s=50,
    )
    lims = [
        min(y_true.min(), y_pred_flat.min()) - 0.5,
        max(y_true.max(), y_pred_flat.max()) + 0.5,
    ]
    ax.plot(lims, lims, "--", color=CB_COLORS["red"], lw=2, label="Perfect prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Quality Score", fontsize=12)
    ax.set_ylabel("Predicted Quality Score", fontsize=12)
    ax.set_title("Predicted vs Actual Wine Quality", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Path | None = None) -> plt.Figure:
    """Plot correlation matrix heatmap with colour-blind friendly colours."""
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(corr.columns, fontsize=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation", fontsize=11)
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    return fig


def set_plot_style() -> None:
    """Apply accessible, readable matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "figure.dpi": 100,
            "savefig.dpi": 150,
        }
    )
