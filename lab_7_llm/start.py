"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import
from pathlib import Path

from admin_utils.constants import DEVICE, GLOBAL_BATCH_SIZE_TEST, GLOBAL_MAX_LENGTH
from core_utils.llm.time_decorator import report_time
from core_utils.project.lab_settings import LabSettings
from lab_7_llm.main import (
    LLMPipeline,
    RawDataImporter,
    RawDataPreprocessor,
    TaskDataset,
    TaskEvaluator,
)


@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    current_path = Path(__file__).parent
    settings = LabSettings(current_path / "settings.json")

    importer = RawDataImporter(settings.parameters.dataset)
    importer.obtain()

    raw_data = importer.raw_data
    assert raw_data is not None

    preprocessor = RawDataPreprocessor(raw_data)
    preprocessor.transform()

    properties = preprocessor.analyze()
    print(properties)

    dataset = TaskDataset(preprocessor.data.iloc[:100])

    pipeline = LLMPipeline(
        settings.parameters.model,
        dataset,
        max_length=GLOBAL_MAX_LENGTH,
        batch_size=GLOBAL_BATCH_SIZE_TEST,
        device=DEVICE
    )
    result = pipeline.infer_sample(dataset[0])
    print(result)

    predictions = pipeline.infer_dataset()
    print(predictions)

    predictions_path = current_path / "dist" / "predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    evaluator = TaskEvaluator(
        predictions_path,
        settings.parameters.metrics
    )
    print(evaluator.run())
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
