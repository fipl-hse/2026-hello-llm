"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import

from pathlib import Path

from admin_utils.constants import (
    DEVICE,
    DIST_PATH,
    GLOBAL_BATCH_SIZE_TEST,
    GLOBAL_MAX_LENGTH,
    GLOBAL_NUM_SAMPLES,
)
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

    if importer.raw_data is None:
        raise ValueError("Raw data is not initialized")
    preprocessor = RawDataPreprocessor(importer.raw_data)
    print(preprocessor.analyze())
    preprocessor.transform()

    dataset = TaskDataset(preprocessor.data.iloc[: GLOBAL_NUM_SAMPLES])

    pipeline = LLMPipeline(
        settings.parameters.model,
        dataset,
        GLOBAL_MAX_LENGTH,
        GLOBAL_BATCH_SIZE_TEST,
        DEVICE)

    print(pipeline.infer_sample(dataset[2]))
    pred_df = pipeline.infer_dataset()
    pred_df.to_csv(path_or_buf=predictions_path, index=False, encoding='utf-8')

    evaluator = TaskEvaluator(predictions_path, settings.parameters.metrics)
    result = evaluator.run()
    print(result)
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
