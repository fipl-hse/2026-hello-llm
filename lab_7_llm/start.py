"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import
from pathlib import Path

from admin_utils.constants import (
    DEVICE,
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
)


@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    settings = LabSettings(Path(__file__).parent / "settings.json")

    importer = RawDataImporter(settings.parameters.dataset)
    importer.obtain()
    if importer.raw_data is None:
        raise ValueError('"importer.raw_data" can not be None!')

    preprocessor = RawDataPreprocessor(importer.raw_data)
    analysis = preprocessor.analyze()
    print(analysis)
    preprocessor.transform()

    dataset = TaskDataset(preprocessor.data.iloc[:GLOBAL_NUM_SAMPLES])

    pipeline = LLMPipeline(
        settings.parameters.model,
        dataset,
        GLOBAL_MAX_LENGTH,
        GLOBAL_BATCH_SIZE_TEST,
        DEVICE,
    )

    sample = dataset[0]
    sample_prediction = pipeline.infer_sample(sample)

    print("Sample question:", sample[0])
    print("Sample prediction:", sample_prediction)

    predictions = pipeline.infer_dataset()

    print(predictions.head())

    predictions_path = Path(__file__).parent / "dist" / "predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8",
    )

    result = predictions
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
