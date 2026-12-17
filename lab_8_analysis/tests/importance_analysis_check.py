"""
Check that compares token importance analysis with the reference values.
"""

import math
from pathlib import Path
from typing import Any, Callable, cast, Type

from torch.utils.data.dataset import Dataset

from admin_utils.constants import (
    ATTENTION_PROBE_TEXT,
    GLOBAL_INFERENCE_BATCH_SIZE,
    GLOBAL_MAX_LENGTH,
    TOKEN_IMPORTANCE_TOP_K,
)
from admin_utils.references.reference_scores import (
    ImportanceAnalytics,
    ReferenceAnalysisScores,
    ReferenceAnalysisScoresType,
)
from core_utils.llm.attention import TOKEN_IMPORTANCE_PATH
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.task_evaluator import AbstractTaskEvaluator
from core_utils.project.lab_settings import LabSettings


def _token_matches(row: dict, token: dict[str, Any], tolerance: float = 1e-4) -> bool:
    """
    Check that a student token equals the reference token.

    Position, token id and text are compared exactly (a missing key
    simply makes the token unequal), the importance score is compared
    with the given tolerance.

    Args:
        row (dict): Student token.
        token (dict[str, Any]): Reference token.
        tolerance (float, optional): Max importance difference. Defaults to 1e-4.

    Returns:
        bool: True if the token matches the reference.
    """
    return (
        row.get("index") == token["index"]
        and row.get("token") == token["token"]
        and row.get("text") == token["text"]
        and abs(float(row.get("importance", 0)) - float(token["importance"])) <= tolerance
    )


def _compare_importance(
    tokens: list[dict],
    reference: ImportanceAnalytics,
    model_name: str,
) -> None:
    """
    Compare student important tokens with the stored reference.

    Both sides are sorted by index, so the tokens are compared as a set,
    ignoring the order of rows in the result.

    Args:
        tokens (list[dict]): Student important tokens.
        reference (ImportanceAnalytics): Stored importance reference.
        model_name (str): Model name.
    """
    assert (
        reference["probe_text"] == ATTENTION_PROBE_TEXT
    ), f"Reference probe text for {model_name} does not match ATTENTION_PROBE_TEXT."

    assert (
        isinstance(tokens, list)
        and len(tokens) == TOKEN_IMPORTANCE_TOP_K
        and all(isinstance(token, dict) for token in tokens)
    ), (
        f"analyze_token_importance must return a list of the {TOKEN_IMPORTANCE_TOP_K} "
        f"most important token dicts, got: {tokens!r}"
    )

    student = sorted(tokens, key=lambda row: row.get("index", -1))
    expected = sorted(reference["top_tokens"], key=lambda token: token["index"])

    for rank, (row, token) in enumerate(zip(student, expected), start=1):
        assert _token_matches(
            row, token
        ), f"Top-{rank} important token for {model_name}: {row!r} does not match {token!r}."


def _compare_ablated_scores(
    result: dict, expected_scores: dict[str, float], model_name: str
) -> None:
    """
    Compare student ablated metrics with the stored reference scores.

    Args:
        result (dict): Student ablated metrics.
        expected_scores (dict[str, float]): Reference ablated metrics.
        model_name (str): Model name.

    Raises:
        ValueError: If a metric value is not a number.
    """
    for metric, reference_value in expected_scores.items():
        student_value = result.get(metric)
        if not isinstance(student_value, (float, int)):
            raise ValueError("Incorrect ablated metric value type!")
        assert math.isclose(student_value, float(reference_value), rel_tol=1e-3, abs_tol=1e-4), (
            f"Ablated {metric} for {model_name} is {student_value}, "
            f"expected {reference_value} after removing the reference important tokens."
        )


def run_importance_analysis_check(
    lab_path: Path,
    pipeline_class: type[AbstractLLMPipeline],
    pipeline_main: Callable,
    task_evaluator: Type[AbstractTaskEvaluator],
) -> bool:
    """
    Check the student's token importance research against the reference.

    Verifies that the reported important tokens match the reference and
    that the metric measured after removing these tokens from the dataset
    inputs matches the reference ablated score.

    Args:
        lab_path (Path): Path to the lab.
        pipeline_class (type[AbstractLLMPipeline]): Pipeline class.
        pipeline_main (Callable): main from this lab.
        task_evaluator (Type[AbstractTaskEvaluator]): Evaluator class.

    Returns:
        bool: True if the check passes.
    """
    settings = LabSettings(lab_path / "settings.json")
    model_name = settings.parameters.model
    references = ReferenceAnalysisScores(scores_type=ReferenceAnalysisScoresType.IMPORTANCE)
    reference = cast(ImportanceAnalytics, references.get(model_name))

    predictions_path = lab_path / "dist" / "predictions.csv"
    ablated_predictions_path = lab_path / "dist" / "predictions_ablated.csv"
    TOKEN_IMPORTANCE_PATH.unlink(missing_ok=True)
    predictions_path.unlink(missing_ok=True)
    ablated_predictions_path.unlink(missing_ok=True)

    pipeline = pipeline_class(
        model_name, Dataset(), GLOBAL_MAX_LENGTH, GLOBAL_INFERENCE_BATCH_SIZE, "cpu"
    )
    tokens = pipeline.analyze_token_importance()  # type: ignore[attr-defined]

    _compare_importance(tokens, reference, model_name)

    assert (
        TOKEN_IMPORTANCE_PATH.is_file() and TOKEN_IMPORTANCE_PATH.stat().st_size > 0
    ), f"Missing token importance chart for {model_name}: {TOKEN_IMPORTANCE_PATH}"

    pipeline_main()

    assert ablated_predictions_path.is_file(), (
        f"Missing ablated predictions for {model_name}: {ablated_predictions_path}. "
        "The mark 10 block of start.py must save them with infer_dataset_without_tokens."
    )

    evaluator = task_evaluator(
        data_path=ablated_predictions_path, metrics=settings.parameters.metrics
    )
    result = evaluator.run()

    _compare_ablated_scores(
        result, reference["ablated_scores"][settings.parameters.dataset], model_name
    )

    return True
