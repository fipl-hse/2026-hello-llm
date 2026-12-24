"""
Check that dataset inference without tokens runs on modified texts.
"""

from collections import Counter
from pathlib import Path
from typing import cast, Sequence

from pandas import DataFrame

from admin_utils.constants import GLOBAL_MAX_LENGTH
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.raw_data_preprocessor import ColumnNames
from lab_8_analysis.tests.infer_dataset_check import build_reference_dataset


def _texts(value: object) -> list[str]:
    """
    Extract all strings from nested inference batches.

    Args:
        value (object): Batch or nested sequence.

    Returns:
        list[str]: Strings in traversal order.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts(item)]
    return []


def run_infer_dataset_without_tokens_check(
    lab_path: Path,
    pipeline_class: type[AbstractLLMPipeline],
) -> bool:
    """
    Check that ablation runs batch inference on texts without removed tokens.

    Args:
        lab_path (Path): Path to the lab.
        pipeline_class (type[AbstractLLMPipeline]): Pipeline class.

    Returns:
        bool: True denotes successful execution.
    """
    model_name, _, dataset = build_reference_dataset(lab_path)
    recorded_token_ids: list[list[int]] = []
    recorded_batches: list[object] = []

    class RecordingPipeline(pipeline_class):  # type: ignore[misc, valid-type]
        """
        Pipeline that records token ablation calls.
        """

        def infer_dataset_without_tokens(self, token_ids: list[int]) -> DataFrame:
            """
            Record token ids and run dataset inference without them.

            Args:
                token_ids (list[int]): Token ids to remove.

            Returns:
                DataFrame: Predictions for texts without the removed tokens.
            """
            recorded_token_ids.append(token_ids)
            return cast(DataFrame, super().infer_dataset_without_tokens(token_ids))

        def _infer_batch(self, sample_batch: Sequence[tuple[str, ...]]) -> list[str]:
            """
            Record the input batch and run the original batch inference.

            Args:
                sample_batch (Sequence[tuple[str, ...]]): Input batch.

            Returns:
                list[str]: Model predictions.
            """
            recorded_batches.append(sample_batch)
            return cast(
                list[str], super()._infer_batch(sample_batch)
            )  # pylint: disable=protected-access

        def get_recorded_batches(self) -> list[object]:
            """
            Return batches passed to ``_infer_batch``.

            Returns:
                list[object]: Recorded input batches.
            """
            return recorded_batches

    pipeline = RecordingPipeline(
        model_name,
        dataset,
        GLOBAL_MAX_LENGTH,
        1,
        "cpu",
    )
    tokenizer = getattr(pipeline, "_tokenizer")
    first_text = dataset[0][0]
    token_ids = cast(list[int], tokenizer(first_text, add_special_tokens=False)["input_ids"])
    assert token_ids, "The tokenizer must produce token ids for the dataset sample."
    token_ids = [token_ids[0]]

    result = pipeline.infer_dataset_without_tokens(token_ids)
    assert recorded_token_ids == [token_ids]
    assert len(result) == len(dataset)
    assert ColumnNames.PREDICTION.value in result.columns

    original_texts = [text for index in range(len(dataset)) for text in dataset[index]]
    recorded = pipeline.get_recorded_batches()
    ablated_texts = [text for batch in recorded for text in _texts(batch)]
    assert recorded and Counter(ablated_texts) != Counter(
        original_texts
    ), "infer_dataset_without_tokens must pass modified texts to _infer_batch."
    return True
