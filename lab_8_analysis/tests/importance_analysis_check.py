"""
Check that compares token importance analysis with the reference values.
"""

import math
from collections import Counter
from collections.abc import Sized
from pathlib import Path
from typing import Callable, cast, Type
from unittest.mock import patch

from pandas import DataFrame
from torch.utils.data.dataset import Dataset

from admin_utils.constants import (
    ATTENTION_PROBE_TEXT,
    GLOBAL_INFERENCE_BATCH_SIZE,
    GLOBAL_MAX_LENGTH,
    TOKEN_IMPORTANCE_TOP_K,
)
from admin_utils.references.analysis_reference_scores import (
    AnalysisReferenceScores,
    AnalysisReferenceScoresType,
    ImportanceAnalytics,
)
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.task_evaluator import AbstractTaskEvaluator
from core_utils.project.lab_settings import LabSettings
from lab_8_analysis.tests.infer_dataset_without_tokens_check import _texts


def _token_matches(row: dict, token: dict[str, int | float | str], tolerance: float = 1e-4) -> bool:
    """
    Check that a student token equals the reference token.

    Position, token id and text are compared exactly (a missing key
    simply makes the token unequal), the importance score is compared
    with the given tolerance.

    Args:
        row (dict): Student token.
        token (dict[str, int | float | str]): Reference token.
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
        and all(
            isinstance(token, dict) and set(token) == {"index", "token", "text", "importance"}
            for token in tokens
        )
    ), (
        f"analyze_token_importance must return a list of the {TOKEN_IMPORTANCE_TOP_K} "
        f"most important token dicts with the expected keys, got: {tokens!r}"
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


def _check_ablation_calls(
    pipeline_class: type[AbstractLLMPipeline],
    pipeline_main: Callable,
    reference: ImportanceAnalytics,
    model_name: str,
) -> None:
    """
    Check that main removes the reference tokens through the pipeline methods.

    Args:
        pipeline_class (type[AbstractLLMPipeline]): Pipeline class.
        pipeline_main (Callable): Lab main.
        reference (ImportanceAnalytics): Importance reference.
        model_name (str): Model name.
    """
    calls: list[list[int]] = []
    original_without_tokens = pipeline_class.infer_dataset_without_tokens
    original_infer_batch = pipeline_class._infer_batch  # pylint: disable=protected-access
    expected_ids = sorted(cast(int, token["token"]) for token in reference["top_tokens"])

    def recording_without_tokens(self: AbstractLLMPipeline, token_ids: list[int]) -> DataFrame:
        assert (
            sorted(token_ids) == expected_ids
        ), f"start.py for {model_name} must call infer_dataset_without_tokens with {expected_ids}"
        calls.append(token_ids)
        with patch.object(
            pipeline_class, "_infer_batch", autospec=True, wraps=original_infer_batch
        ) as infer_batch:
            result = cast(DataFrame, original_without_tokens(self, token_ids))
        dataset = self._dataset  # pylint: disable=protected-access
        texts = [text for index in range(len(cast(Sized, dataset))) for text in dataset[index]]
        ablated = [text for call in infer_batch.call_args_list for text in _texts(call.args[1])]
        assert ablated and Counter(ablated) != Counter(
            texts
        ), f"infer_dataset_without_tokens for {model_name} must infer ablated texts"
        return result

    pipeline_class.infer_dataset_without_tokens = recording_without_tokens
    try:
        pipeline_main()
    finally:
        pipeline_class.infer_dataset_without_tokens = original_without_tokens
    assert calls, f"start.py for {model_name} must call infer_dataset_without_tokens"


def run_importance_analysis_check(
    lab_path: Path,
    pipeline_class: type[AbstractLLMPipeline],
    pipeline_main: Callable,
    task_evaluator: Type[AbstractTaskEvaluator],
) -> bool:
    """
    Check the student's token importance research against the reference.

    Verifies that the reported important tokens and the metric measured
    after removing them from the dataset inputs match the reference, and
    that main ablates the dataset through the pipeline methods.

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
    references = AnalysisReferenceScores(scores_type=AnalysisReferenceScoresType.IMPORTANCE)
    reference = cast(ImportanceAnalytics, references.get(model_name))

    predictions_path = lab_path / "dist" / "predictions.csv"
    ablated_predictions_path = lab_path / "dist" / "predictions_ablated.csv"
    predictions_path.unlink(missing_ok=True)
    ablated_predictions_path.unlink(missing_ok=True)

    pipeline = pipeline_class(
        model_name, Dataset(), GLOBAL_MAX_LENGTH, GLOBAL_INFERENCE_BATCH_SIZE, "cpu"
    )
    tokens = pipeline.analyze_token_importance(
        text=ATTENTION_PROBE_TEXT, top_k=TOKEN_IMPORTANCE_TOP_K
    )

    _compare_importance(tokens, reference, model_name)

    _check_ablation_calls(pipeline_class, pipeline_main, reference, model_name)

    assert ablated_predictions_path.is_file(), (
        f"Missing ablated predictions for {model_name}: {ablated_predictions_path}. "
        "The mark 10 block of start.py must save them with infer_dataset_without_tokens."
    )

    result = task_evaluator(
        data_path=ablated_predictions_path, metrics=settings.parameters.metrics
    ).run()

    _compare_ablated_scores(
        result, reference["ablated_scores"][settings.parameters.dataset], model_name
    )

    return True
