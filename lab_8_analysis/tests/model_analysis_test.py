"""
Checks that the model is being analyzed correctly
"""

from pathlib import Path

import pytest

from lab_8_analysis.main import LLMPipeline
from lab_8_analysis.tests.model_analysis_check import run_model_analysis_check


@pytest.mark.lab_8_analysis
@pytest.mark.mark6
@pytest.mark.mark8
@pytest.mark.mark10
def test_analyze_ideal() -> None:
    """
    Ideal analyze scenario
    """
    assert run_model_analysis_check(Path(__file__).parent.parent, LLMPipeline) is True
