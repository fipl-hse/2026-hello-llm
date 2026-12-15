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
    predictions_path = current_path / "dist/predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    settings = LabSettings(current_path / "settings.json")

    importer = RawDataImporter(settings.parameters.dataset)
    importer.obtain()

    preprocessor = RawDataPreprocessor(importer.raw_data)
    print(preprocessor.analyze())
    preprocessor.transform()

    dataset = TaskDataset(preprocessor.data.iloc[: 100])

    pipeline = LLMPipeline(
        settings.parameters.model,
        dataset,
        GLOBAL_MAX_LENGTH,
        GLOBAL_BATCH_SIZE_TEST,
        DEVICE)

    print(pipeline.infer_sample(dataset[2]))
    pred_df = pipeline.infer_dataset()
    pred_df.to_csv(predictions_path)

    evaluator = TaskEvaluator(predictions_path, settings.parameters.metrics)
    result = evaluator.run().get('f1')
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
