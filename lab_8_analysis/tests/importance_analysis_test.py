"""
Checks that token importance analysis and ablation quality are correct.
"""

from pathlib import Path

import pytest

from lab_8_analysis.main import LLMPipeline, TaskEvaluator
from lab_8_analysis.start import main
from lab_8_analysis.tests.importance_analysis_check import (
    run_importance_analysis_check,
)


@pytest.mark.lab_8_analysis
@pytest.mark.mark10
def test_importance_analysis_ideal() -> None:
    """
    Ideal token importance and ablation scenario.
    """
    assert (
        run_importance_analysis_check(
            Path(__file__).parent.parent, LLMPipeline, main, TaskEvaluator
        )
        is True
    )
