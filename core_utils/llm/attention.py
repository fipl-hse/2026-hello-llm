"""
Utilities for attention analysis and visualisation.
"""

from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    print('Library "torch" not installed. Failed to import.')
    torch = None  # type: ignore

try:
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]
except ImportError:
    print('Library "matplotlib" not installed. Failed to import.')
    plt = None  # type: ignore

try:
    import seaborn as sns  # type: ignore[import-untyped]
except ImportError:
    print('Library "seaborn" not installed. Failed to import.')
    sns = None  # type: ignore


ATTENTION_HEATMAP_PATH = (
    Path(__file__).parents[2] / "lab_8_analysis" / "dist" / "attention_heatmap.png"
)

TOKEN_IMPORTANCE_PATH = (
    Path(__file__).parents[2] / "lab_8_analysis" / "dist" / "token_importance.png"
)


def plot_attention_heatmap(
    matrix: torch.Tensor,
    tokens: list[str],
    layer: int = 0,
    head: int = 0,
) -> Path:
    """
    Plot and save an attention heatmap with token labels.

    Args:
        matrix (torch.Tensor): Square attention matrix.
        tokens (list[str]): Token labels for both axes.
        layer (int, optional): Attention layer index. Defaults to 0.
        head (int, optional): Attention head index. Defaults to 0.

    Raises:
        ImportError: If matplotlib or seaborn is not installed.
        ValueError: If matrix is not square or token count does not match.

    Returns:
        Path: Path to the saved image.
    """
    if plt is None or sns is None:
        raise ImportError(
            "Attention plotting requires matplotlib and seaborn. "
            "Install them with 'pip install matplotlib seaborn'."
        )

    data: np.ndarray = np.asarray(matrix)

    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError("Attention matrix must be a square 2D array")

    if len(tokens) != data.shape[0]:
        raise ValueError("Token count must match the attention matrix size")

    destination = ATTENTION_HEATMAP_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(10.0, 8.0))
    sns.heatmap(
        data,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Blues",
        square=True,
        cbar_kws={"label": "Attention weight"},
        ax=axes,
    )
    axes.set_title(f"Attention heatmap, layer {layer}, head {head}")
    axes.set_xlabel("Keys (tokens being attended to)")
    axes.set_ylabel("Queries (tokens attending)")
    plt.setp(axes.get_xticklabels(), rotation=45, ha="right")
    plt.setp(axes.get_yticklabels(), rotation=0)
    figure.tight_layout()
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)

    return destination


def plot_token_importance(importances: torch.Tensor, tokens: list[str]) -> Path:
    """
    Plot and save a bar chart of token importance with token labels.

    Args:
        importances (torch.Tensor): 1D tensor with one importance score per token.
        tokens (list[str]): Token labels for the horizontal axis.

    Raises:
        ImportError: If matplotlib or seaborn is not installed.
        ValueError: If importances is not 1D or token count does not match.

    Returns:
        Path: Path to the saved image.
    """
    if plt is None or sns is None:
        raise ImportError(
            "Attention plotting requires matplotlib and seaborn. "
            "Install them with 'pip install matplotlib seaborn'."
        )

    data: np.ndarray = np.asarray(importances)

    if data.ndim != 1:
        raise ValueError("Importance scores must be a 1D array")

    if len(tokens) != data.shape[0]:
        raise ValueError("Token count must match the number of importance scores")

    destination = TOKEN_IMPORTANCE_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(10.0, 8.0))
    sns.barplot(x=tokens, y=data, ax=axes)
    axes.set_title("Token importance (mean received attention over all layers and heads)")
    axes.set_xlabel("Tokens")
    axes.set_ylabel("Mean received attention")
    plt.setp(axes.get_xticklabels(), rotation=45, ha="right")
    figure.tight_layout()
    figure.savefig(destination, dpi=300, bbox_inches="tight")
    plt.close(figure)

    return destination
