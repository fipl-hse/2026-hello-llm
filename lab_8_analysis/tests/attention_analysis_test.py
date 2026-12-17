"""
Checks that attention analysis and heatmap generation are correct.
"""

from pathlib import Path

import pytest

from lab_8_analysis.main import LLMPipeline
from lab_8_analysis.tests.attention_analysis_check import (
    run_attention_analysis_check,
)


@pytest.mark.lab_8_analysis
@pytest.mark.mark8
@pytest.mark.mark10
def test_attention_analysis_ideal() -> None:
    """
    Ideal attention extraction and artifact scenario.
    """
    assert run_attention_analysis_check(Path(__file__).parent.parent, LLMPipeline) is True
