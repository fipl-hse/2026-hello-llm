"""
Check that compares dataset inference with the reference predictions.
"""

import json
from pathlib import Path
from typing import cast

from pandas import DataFrame

from admin_utils.constants import GLOBAL_MAX_LENGTH
from admin_utils.references.helpers import get_ner_models
from admin_utils.references.reference_scores import (
    ReferenceAnalysisScores,
    ReferenceAnalysisScoresType,
)
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.raw_data_preprocessor import ColumnNames
from core_utils.project.lab_settings import LabSettings
from lab_8_analysis.main import TaskDataset


class MockDataset(TaskDataset):
    """
    Dataset built from the reference inference queries.
    """

    def __init__(
        self,
        samples: list[tuple[str, ...]],
        targets: list[str | list[int]],
    ) -> None:
        """
        Initialize the dataset.

        Args:
            samples (list[tuple[str, ...]]): Input texts for every task query.
            targets (list[str | list[int]]): References for every task query.
        """
        is_ner = bool(targets) and isinstance(targets[0], list)
        sources = [list(sample) if is_ner else sample[0] for sample in samples]
        super().__init__(
            DataFrame(
                {
                    ColumnNames.SOURCE.value: sources,
                    ColumnNames.TARGET.value: targets,
                }
            )
        )
        self._samples = samples

    def __getitem__(self, index: int) -> tuple[str, ...]:
        """
        Return input texts of the sample by index.

        Args:
            index (int): Index of the sample.

        Returns:
            tuple[str, ...]: Input texts for inference.
        """
        return self._samples[index]


def build_reference_dataset(lab_path: Path) -> tuple[str, list[str], MockDataset]:
    """
    Build the mock dataset and expected predictions from inference references.

    Args:
        lab_path (Path): Path to the lab.

    Returns:
        tuple[str, list[str], MockDataset]: Model name, expected predictions and dataset.
    """
    settings = LabSettings(lab_path / "settings.json")
    model_name = settings.parameters.model
    references = cast(
        dict[str, str],
        ReferenceAnalysisScores(scores_type=ReferenceAnalysisScoresType.INFERENCE).get(model_name),
    )

    expected = list(references.values())
    is_ner = model_name in get_ner_models()
    samples = [
        tuple(query.split(" ")) if is_ner else tuple(query.split("[TEST SEP]"))
        for query in references
    ]
    targets = [
        cast(list[int], json.loads(prediction)) if is_ner else prediction for prediction in expected
    ]
    return model_name, expected, MockDataset(samples, targets)


def run_infer_dataset_check(lab_path: Path, pipeline_class: type[AbstractLLMPipeline]) -> bool:
    """
    Check that dataset inference returns the reference predictions for any task.

    Args:
        lab_path (Path): Path to the lab.
        pipeline_class (type[AbstractLLMPipeline]): Pipeline class.

    Returns:
        bool: True denotes successful execution.
    """
    model_name, expected, dataset = build_reference_dataset(lab_path)

    pipeline = pipeline_class(
        model_name,
        dataset,
        GLOBAL_MAX_LENGTH,
        1,
        "cpu",
    )
    predictions = [str(value) for value in pipeline.infer_dataset()[ColumnNames.PREDICTION.value]]

    assert predictions == expected, (
        f"Inference of the {model_name} model on the dataset is incorrect.\n"
        f"Expected: {expected}\n"
        f"Actual: {predictions}"
    )
    return True
