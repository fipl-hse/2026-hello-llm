"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import

import json
from pathlib import Path

import pandas as pd

from admin_utils.constants import DEVICE, GLOBAL_BATCH_SIZE_TEST, GLOBAL_MAX_LENGTH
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

    current_path = Path(__file__).parent
    settings = LabSettings(current_path / "settings.json")
    if settings.parameters is None:
        raise ValueError("Parameters are missing in settings.")

    print(
        f"\n\n{'#' * 10} Mark 4: Loading of the chosen model and the chosen dataset {'#' * 10}\n\n"
    )
    model_name = settings.parameters.model
    dataset_name = settings.parameters.dataset

    if dataset_name is None:
        raise ValueError("Dataset name hasn't been specified")
    importer = RawDataImporter(dataset_name)
    importer.obtain()
    if importer.raw_data is None:
        raise ValueError("Raw data is None")
    preprocessor = RawDataPreprocessor(importer.raw_data)
    preprocessor.transform()

    if preprocessor.data is None:
        raise ValueError("Data is None after transform")
    dataset = TaskDataset(preprocessor.data.iloc[:100])

    pipeline = LLMPipeline(
        model_name=model_name,
        dataset=dataset,
        max_length=GLOBAL_MAX_LENGTH,
        batch_size=GLOBAL_BATCH_SIZE_TEST,
        device=DEVICE,
    )

    print(f"\nLoaded model: {model_name}")
    print(f"Loaded dataset: {dataset_name}")

    print(f"\n{'#' * 10} Mark 6: Dataset properties analysis {'#' * 10}\n")
    dataset_properties = preprocessor.analyze()
    print(dataset_properties)

    print(
        f"\n{'#' * 10} Mark 8: Model inference on one sample from the dataset \
        and on the whole dataset {'#' * 10}\n"
    )

    sample = dataset[0]
    print(f"Sample:\n{sample}")
    print(f"Prediction:\n{pipeline.infer_sample(sample)}")
    ds = pipeline.infer_dataset()
    output_path = Path(__file__).parent / "dist" / "predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_csv(output_path, index=False)
    print(f"\nPredictions have been saved: {output_path}")

    print("\nPredictions checks:")
    assert output_path.exists() and output_path.stat().st_size > 0, (
        "File is missing or empty."
    )
    result = pd.read_csv(output_path, keep_default_na=False)
    assert "target" in result.columns and "predictions" in result.columns, (
        "Incorrect columns."
    )
    print('File has "target" and "predictions" columns.')
    assert len(result) == 100, "Incorrect number of rows."
    print("File has 100 rows.")
    assert result[["target", "predictions"]].notna().all().all(), "Empty rows."
    print("No empty values in rows.")

    with pd.option_context("display.max_rows", None, "display.width", None):
        print(result)

    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
