"""
Checks that E2E scenario allows to get desired metrics values
"""

from pathlib import Path

import pytest

from lab_7_llm.tests.metric_check_test import run_metrics_check
from lab_8_analysis.main import TaskEvaluator
from lab_8_analysis.start import main


@pytest.mark.lab_8_analysis
@pytest.mark.mark6
@pytest.mark.mark8
@pytest.mark.mark10
def test_e2e_ideal() -> None:
    """
    Ideal metrics check scenario
    """
    (Path(__file__).parent.parent / "dist" / "predictions.csv").unlink(missing_ok=True)
    assert (
        run_metrics_check(Path(__file__).parent.parent, main, task_evaluator=TaskEvaluator) is True
    )
