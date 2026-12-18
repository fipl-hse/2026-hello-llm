"""
Laboratory work.

Working with Large Language Models.
"""

from pathlib import Path

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called
from typing import Iterable, Sequence

import pandas as pd
import torch
from datasets import load_dataset
from evaluate import load
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.metrics import Metrics
from core_utils.llm.raw_data_importer import AbstractRawDataImporter
from core_utils.llm.raw_data_preprocessor import AbstractRawDataPreprocessor, ColumnNames
from core_utils.llm.task_evaluator import AbstractTaskEvaluator
from core_utils.llm.time_decorator import report_time


class RawDataImporter(AbstractRawDataImporter):
    """
    A class that imports the HuggingFace dataset.
    """

    @report_time
    def obtain(self) -> None:
        """
        Download a dataset.

        Raises:
            TypeError: In case of downloaded dataset is not pd.DataFrame
        """
        dataset = load_dataset(self._hf_name, split="test")
        self._raw_data = dataset.to_pandas()
        if not isinstance(self._raw_data, pd.DataFrame):
            raise TypeError("Downloaded dataset is not a pd.DataFrame.")


class RawDataPreprocessor(AbstractRawDataPreprocessor):
    """
    A class that analyzes and preprocesses a dataset.
    """

    def analyze(self) -> dict:
        """
        Analyze a dataset.

        Returns:
            dict: Dataset key properties
        """
        data = self._raw_data.copy()

        clean_data = data.replace("", pd.NA).dropna()
        empty_rows = len(data) - len(clean_data)

        lengths = clean_data["ru"].str.len()

        return {
            "dataset_number_of_samples": len(data),
            "dataset_columns": len(data.columns),
            "dataset_duplicates": int(data.duplicated().sum()),
            "dataset_empty_rows": empty_rows,
            "dataset_sample_min_len": int(lengths.min()),
            "dataset_sample_max_len": int(lengths.max())
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        data = self._raw_data.copy()

        data = data.dropna()

        columns_to_drop = ["de", "en", "fr", "it", "nl", "pl"]
        data = data.drop(columns=columns_to_drop)

        data = data.rename(columns={
            "ru": ColumnNames.SOURCE.value,
            "es": ColumnNames.TARGET.value
        })

        data = data.drop_duplicates()
        data = data.reset_index(drop=True)

        self._data = data


class TaskDataset(Dataset):
    """
    A class that converts pd.DataFrame to Dataset and works with it.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """
        Initialize an instance of TaskDataset.

        Args:
            data (pandas.DataFrame): Original data
        """
        self._data = data

    def __len__(self) -> int:
        """
        Return the number of items in the dataset.

        Returns:
            int: The number of items in the dataset
        """
        return len(self._data)

    def __getitem__(self, index: int) -> tuple[str, ...]:
        """
        Retrieve an item from the dataset by index.

        Args:
            index (int): Index of sample in dataset

        Returns:
            tuple[str, ...]: The item to be received
        """
        row = self._data.iloc[index]
        return (row[ColumnNames.SOURCE.value], row[ColumnNames.TARGET.value])

    @property
    def data(self) -> DataFrame:
        """
        Property with access to preprocessed DataFrame.

        Returns:
            pandas.DataFrame: Preprocessed DataFrame
        """
        return self._data


class LLMPipeline(AbstractLLMPipeline):
    """
    A class that initializes a model and infers it.
    """

    def __init__(
        self, model_name: str, dataset: TaskDataset, max_length: int, batch_size: int, device: str
    ) -> None:
        """
        Initialize an instance.

        Args:
            model_name (str): The name of the pre-trained model
            dataset (TaskDataset): The dataset used
            max_length (int): The maximum length of generated sequence
            batch_size (int): The size of the batch inside DataLoader
            device (str): The device for inference
        """
        super().__init__(model_name, dataset, max_length, batch_size, device)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=torch.float32
        ).to(device)

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)

    @report_time
    def infer_sample(self, sample: tuple[str, ...]) -> str | None:
        """
        Infer model on a single sample.

        Args:
            sample (tuple[str, ...]): The given sample for inference with model

        Returns:
            str | None: A prediction
        """
        if self._model is None:
            return None

        return self._infer_batch([sample])[0]

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """
        dataloader = DataLoader(
            self._dataset, batch_size=self._batch_size
        )

        targets = []
        predictions = []

        for sources, batch_targets in dataloader:
            sample_batch = list(zip(sources, batch_targets))

            predictions.extend(self._infer_batch(sample_batch))
            targets.extend(batch_targets)

        return pd.DataFrame({
            ColumnNames.TARGET.value: targets,
            ColumnNames.PREDICTION.value: predictions
        })

    @torch.no_grad()
    def _infer_batch(self, sample_batch: Sequence[tuple[str, ...]]) -> list[str]:
        """
        Infer model on a single batch.

        Args:
            sample_batch (Sequence[tuple[str, ...]]): Batch to infer the model

        Returns:
            list[str]: Model predictions as strings
        """
        sources = [sample[0] for sample in sample_batch]

        inputs = self._tokenizer(
            sources,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_length
        ).to(self._device)

        outputs = self._model.generate(
            **inputs,
            max_length=self._max_length
        )

        predictions: list[str] = self._tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )

        return predictions


class TaskEvaluator(AbstractTaskEvaluator):
    """
    A class that compares prediction quality using the specified metric.
    """

    def __init__(self, data_path: Path, metrics: Iterable[Metrics]) -> None:
        """
        Initialize an instance of Evaluator.

        Args:
            data_path (pathlib.Path): Path to predictions
            metrics (Iterable[Metrics]): List of metrics to check
        """
        self._data_path = data_path
        self._metrics = metrics

    def run(self) -> dict:
        """
        Evaluate the predictions against the references using the specified metric.

        Returns:
            dict: A dictionary containing information about the calculated metric
        """
        data = pd.read_csv(self._data_path)

        predictions = data[ColumnNames.PREDICTION.value].tolist()
        references = [[target] for target in data[ColumnNames.TARGET.value]]

        results = {}

        for metric in self._metrics:
            metric_name = metric.value
            evaluator = load(metric_name)

            score = evaluator.compute(
                predictions=predictions,
                references=references
            )

            results[metric_name] = score[metric_name]

        return results
