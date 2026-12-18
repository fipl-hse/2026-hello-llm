"""
Reference scores for the laboratory work 8 analysis tasks.
"""

# pylint: disable=too-few-public-methods
import json
from enum import Enum
from pathlib import Path
from typing import TypedDict


class AttentionAnalytics(TypedDict):
    """
    Attention analytics reference.
    """

    probe_text: str
    layer: int
    head: int
    top_pairs: list[dict[str, int | float | str]]


class ImportanceAnalytics(TypedDict):
    """
    Token importance analytics reference.
    """

    probe_text: str
    top_tokens: list[dict[str, int | float | str]]
    ablated_scores: dict[str, dict[str, float]]


class AnalysisReferenceScoresType(Enum):
    """
    Type of analysis reference.
    """

    ATTENTION = "attention"
    IMPORTANCE = "importance"


class AnalysisReferenceScores:
    """
    Manager of attention and token importance reference scores.
    """

    def __init__(self, scores_type: AnalysisReferenceScoresType) -> None:
        """
        Initialize AnalysisReferenceScores.

        Args:
            scores_type (AnalysisReferenceScoresType): Type of score.
        """
        config_path = (
            Path(__file__).parent / "gold" / f"reference_{scores_type.value}_analytics.json"
        )

        with config_path.open(encoding="utf-8") as config_file:
            self._dto = json.load(config_file)

    def get(self, item: str) -> AttentionAnalytics | ImportanceAnalytics:
        """
        Get analysis reference for a model.

        Args:
            item (str): Model name.

        Returns:
            AttentionAnalytics | ImportanceAnalytics: A reference entry.
        """
        result: AttentionAnalytics | ImportanceAnalytics = self._dto[item]
        return result
