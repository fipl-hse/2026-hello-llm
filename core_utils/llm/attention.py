"""
Utilities for attention analysis and visualisation.
"""

from pathlib import Path

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    print('Library "torch" not installed. Failed to import.')
    torch = None  # type: ignore

try:
    import seaborn as sns  # type: ignore
except ImportError:
    print('Library "seaborn" not installed. Failed to import.')
    sns = None  # type: ignore


def plot_attention_heatmap(
    matrix: torch.Tensor,
    tokens: list[str],
    destination: Path,
    layer: int,
    head: int,
) -> Path:
    """
    Plot and save an attention heatmap with token labels.

    Args:
        matrix (torch.Tensor): Square attention matrix.
        tokens (list[str]): Token labels for both axes.
        destination (Path): Output path.
        layer (int): Attention layer index.
        head (int): Attention head index.

    Raises:
        ImportError: If seaborn is not installed.
        ValueError: If matrix is not square or token count does not match.

    Returns:
        Path: Path to the saved image.
    """
    if sns is None:
        raise ImportError("Attention plotting requires seaborn. Install it first.")

    data: np.ndarray = np.asarray(matrix)

    if data.ndim != 2 or data.shape[0] != data.shape[1]:
        raise ValueError("Attention matrix must be a square 2D array")

    if len(tokens) != data.shape[0]:
        raise ValueError("Token count must match the attention matrix size")

    destination.parent.mkdir(parents=True, exist_ok=True)

    axes = sns.heatmap(
        data,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Blues",
        square=True,
    )
    axes.set_title(f"Attention heatmap, layer {layer}, head {head}")
    axes.figure.savefig(destination, dpi=300, bbox_inches="tight")
    axes.figure.clear()

    return destination
