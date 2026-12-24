"""
Check that compares attention analysis with the reference values.
"""

from pathlib import Path

from torch.utils.data.dataset import Dataset

from admin_utils.constants import (
    ATTENTION_PROBE_TEXT,
    ATTENTION_TOP_K,
    GLOBAL_INFERENCE_BATCH_SIZE,
    GLOBAL_MAX_LENGTH,
)
from admin_utils.references.analysis_reference_scores import (
    AnalysisReferenceScores,
    AnalysisReferenceScoresType,
    AttentionAnalytics,
)
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.project.lab_settings import LabSettings


def _pair_matches(row: dict, pair: dict[str, int | float | str], tolerance: float = 1e-4) -> bool:
    """
    Check that a student pair equals the reference pair.

    Positions, token ids and texts are compared exactly (a missing key
    simply makes the pair unequal), the attention strength is compared
    with the given tolerance.

    Args:
        row (dict): Student pair.
        pair (dict[str, int | float | str]): Reference pair.
        tolerance (float, optional): Max attention difference. Defaults to 1e-4.

    Returns:
        bool: True if the pair matches the reference.
    """
    return (
        row.get("query_index") == pair["query_index"]
        and row.get("query_token") == pair["query_token"]
        and row.get("query_text") == pair["query_text"]
        and row.get("key_index") == pair["key_index"]
        and row.get("key_token") == pair["key_token"]
        and row.get("key_text") == pair["key_text"]
        and abs(float(row.get("attention", 0)) - float(pair["attention"])) <= tolerance
    )


def _compare_attention(
    attention: list[dict],
    reference: AttentionAnalytics,
    model_name: str,
) -> None:
    """
    Compare student top pairs with the stored reference.

    Both sides are sorted by (query_index, key_index), so the pairs are
    compared as a set, ignoring the order of rows in the result.

    Args:
        attention (list[dict]): Student top pairs.
        reference (AttentionAnalytics): Stored attention reference.
        model_name (str): Model name.
    """
    assert (
        reference["probe_text"] == ATTENTION_PROBE_TEXT
    ), f"Reference probe text for {model_name} does not match ATTENTION_PROBE_TEXT."

    assert (
        isinstance(attention, list)
        and len(attention) == ATTENTION_TOP_K
        and all(
            isinstance(pair, dict)
            and set(pair)
            == {
                "query_index",
                "query_token",
                "query_text",
                "key_index",
                "key_token",
                "key_text",
                "attention",
            }
            for pair in attention
        )
    ), (
        f"analyze_attention must return a list of the {ATTENTION_TOP_K} "
        f"strongest token pair dicts with the expected keys, got: {attention!r}"
    )

    student = sorted(attention, key=lambda row: (row.get("query_index"), row.get("key_index")))
    expected = sorted(
        reference["top_pairs"], key=lambda pair: (pair["query_index"], pair["key_index"])
    )

    for rank, (row, pair) in enumerate(zip(student, expected), start=1):
        assert _pair_matches(
            row, pair
        ), f"Top-{rank} pair for {model_name}: {row!r} does not match {pair!r}."


def run_attention_analysis_check(
    lab_path: Path,
    pipeline_class: type[AbstractLLMPipeline],
) -> bool:
    """
    Check the student's attention extraction and artifacts against the reference.

    Args:
        lab_path (Path): Path to the lab.
        pipeline_class (type[AbstractLLMPipeline]): Pipeline class.

    Returns:
        bool: True if the check passes.
    """
    settings = LabSettings(lab_path / "settings.json")
    model_name = settings.parameters.model
    references = AnalysisReferenceScores(scores_type=AnalysisReferenceScoresType.ATTENTION)

    pipeline = pipeline_class(
        model_name,
        Dataset(),
        GLOBAL_MAX_LENGTH,
        GLOBAL_INFERENCE_BATCH_SIZE,
        "cpu",
    )
    attention_heatmap_path = lab_path / "dist" / "attention_heatmap.png"
    attention_heatmap_path.unlink(missing_ok=True)
    result = pipeline.analyze_attention(
        text=ATTENTION_PROBE_TEXT, top_k=ATTENTION_TOP_K, layer=0, head=0
    )

    _compare_attention(result, references.get(model_name), model_name)  # type: ignore[arg-type]

    assert (
        attention_heatmap_path.is_file() and attention_heatmap_path.stat().st_size > 0
    ), f"Missing attention heatmap for {model_name}: {attention_heatmap_path}"

    return True
