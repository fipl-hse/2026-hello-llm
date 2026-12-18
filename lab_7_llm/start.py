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

    if importer.raw_data is None:
        raise ValueError("Raw data is None")
    preprocessor = RawDataPreprocessor(importer.raw_data)
    info = preprocessor.analyze()
    print(info)
    preprocessor.transform()

    dataset = TaskDataset(preprocessor.data.iloc[:GLOBAL_NUM_SAMPLES])

    pipeline = LLMPipeline(
        model_name=settings.parameters.model,
        dataset=dataset,
        max_length=GLOBAL_MAX_LENGTH,
        batch_size=GLOBAL_BATCH_SIZE_TEST,
        device=DEVICE,
    )

    sample = dataset[0]
    prediction = pipeline.infer_sample(sample)
    print(f"Question: {sample[0]}")
    print(f"Prediction: {prediction}")

    infered_dataset = pipeline.infer_dataset()
    print(infered_dataset.head())

    result_csv_path = current_path / "dist" / "predictions.csv"
    result_csv_path.parent.mkdir(exist_ok=True, parents=True)
    infered_dataset.to_csv(result_csv_path, index=False, encoding="utf-8")

    evaluator = TaskEvaluator(result_csv_path, settings.parameters.metrics)
    result = evaluator.run()
    print(result)

    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
