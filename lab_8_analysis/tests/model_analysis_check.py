"""
Check that compares model analysis with the reference values
"""

# pylint: disable=import-error, duplicate-code

from pathlib import Path

from torch.utils.data.dataset import Dataset

from admin_utils.constants import GLOBAL_INFERENCE_BATCH_SIZE, GLOBAL_MAX_LENGTH
from admin_utils.references.reference_scores import (
    ReferenceAnalysisScores,
    ReferenceAnalysisScoresType,
)
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.project.lab_settings import LabSettings


def run_model_analysis_check(lab_path: Path, pipeline_class: type[AbstractLLMPipeline]) -> bool:
    """
    Evaluate metrics from a lab.

    Args:
        lab_path (Path): path to lab
        pipeline_class (type[AbstractLLMPipeline]): pipeline class

    Returns:
        bool: True denotes successful execution.
    """

    settings = LabSettings(lab_path / "settings.json")
    device = "cpu"

    fake_dataset = Dataset()
    pipeline = pipeline_class(
        settings.parameters.model,
        fake_dataset,
        GLOBAL_MAX_LENGTH,
        GLOBAL_INFERENCE_BATCH_SIZE,
        device,
    )
    model_analysis = pipeline.analyze_model()
    references = ReferenceAnalysisScores(scores_type=ReferenceAnalysisScoresType.MODEL)

    model_name = settings.parameters.model

    if references.get(model_name) != model_analysis:
        assert False, f"Model {settings.parameters.model} analysis is incorrect"
    return True
