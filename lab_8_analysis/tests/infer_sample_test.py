"""
Checks the inference of the model
"""

# pylint: disable=duplicate-code
from pathlib import Path

import pytest

from lab_7_llm.tests.infer_sample_test import run_model_inference_check
from lab_8_analysis.main import LLMPipeline


@pytest.mark.lab_8_analysis
@pytest.mark.mark4
@pytest.mark.mark6
@pytest.mark.mark8
@pytest.mark.mark10
def test_analyze_ideal() -> None:
    """
    Ideal inference scenario
    """
    assert run_model_inference_check(Path(__file__).parent.parent, LLMPipeline) is True
