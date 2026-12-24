"""
Checks the inference of the whole dataset
"""

from pathlib import Path

import pytest

from lab_8_analysis.main import LLMPipeline
from lab_8_analysis.tests.infer_dataset_check import run_infer_dataset_check


@pytest.mark.lab_8_analysis
@pytest.mark.mark4
@pytest.mark.mark6
@pytest.mark.mark8
@pytest.mark.mark10
def test_infer_dataset_ideal() -> None:
    """
    Ideal dataset inference scenario
    """
    assert run_infer_dataset_check(Path(__file__).parent.parent, LLMPipeline) is True
