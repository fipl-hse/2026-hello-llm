"""
Starter for demonstration of laboratory work.
"""

from pathlib import Path

# pylint: disable=too-many-locals, undefined-variable, unused-import
from admin_utils.constants import DEVICE, GLOBAL_BATCH_SIZE_TEST, GLOBAL_MAX_LENGTH
from core_utils.llm.time_decorator import report_time
from core_utils.project.lab_settings import LabSettings
from lab_7_llm.main import LLMPipeline, RawDataImporter, RawDataPreprocessor, TaskDataset

SETTINGS_PATH = Path(__file__).parent / "settings.json"
@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    settings = LabSettings(SETTINGS_PATH)
    importer = RawDataImporter(settings.parameters.dataset)
    importer.obtain()
    if importer.raw_data is None:
        raise ValueError('"importer.raw_data" is None')

    preprocessor = RawDataPreprocessor(importer.raw_data)

    preprocessor.transform()
    prep = preprocessor.analyze()
    print('--------------')
    print(prep)
    print('--------------')

    dataset = TaskDataset(preprocessor.data.iloc[:100])

    pipeline = LLMPipeline(settings.parameters.model, dataset,
                           GLOBAL_MAX_LENGTH, GLOBAL_BATCH_SIZE_TEST, DEVICE)

    result = pipeline.infer_sample(dataset[0])
    print('--------------')
    print(dataset[0][0], '\n', result)
    print('--------------')
    result_path = Path(__file__).parent / "dist" / "predictions.csv"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = pipeline.infer_dataset()
    predictions.to_csv(result_path)
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
