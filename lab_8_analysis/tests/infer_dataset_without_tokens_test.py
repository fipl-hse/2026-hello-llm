"""
Checks the inference of the dataset without important tokens
"""

from pathlib import Path

import pytest

from lab_8_analysis.main import LLMPipeline
from lab_8_analysis.tests.infer_dataset_without_tokens_check import (
    run_infer_dataset_without_tokens_check,
)


@pytest.mark.lab_8_analysis
@pytest.mark.mark10
def test_infer_dataset_without_tokens_ideal() -> None:
    """
    Ideal dataset inference without important tokens scenario
    """
    assert run_infer_dataset_without_tokens_check(Path(__file__).parent.parent, LLMPipeline) is True
