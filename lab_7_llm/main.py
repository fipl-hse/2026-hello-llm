"""
Laboratory work.

Working with Large Language Models.
"""

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called
import re
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import torch
from datasets import load_dataset
from evaluate import load
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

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
        raw_data = load_dataset(
            self._hf_name,
            name="simplified",
            split="validation",
        )
        if hasattr(raw_data, "to_pandas"):
            raw_data = raw_data.to_pandas()

        if not isinstance(raw_data, pd.DataFrame):
            raise TypeError("Downloaded dataset is not pd.DataFrame")

        self._raw_data = raw_data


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
        data["labels"] = data["labels"].apply(tuple)
        data = data.replace("", pd.NA)

        lengths = data.dropna()["ru_text"].astype(str).str.len()

        return {
            "dataset_number_of_samples": int(len(self._raw_data)),
            "dataset_columns": int(len(self._raw_data.columns)),
            "dataset_duplicates": int(data.duplicated().sum()),
            "dataset_empty_rows": int(data.isna().any(axis=1).sum()),
            "dataset_sample_min_len": int(lengths.min()),
            "dataset_sample_max_len": int(lengths.max()),
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        data = self._raw_data.copy()
        data["labels"] = data["labels"].apply(tuple)
        data = data.drop(columns=["id", "text"])

        excluded_labels = {0, 4, 5, 6, 7, 8, 10, 12, 15, 18, 21, 22, 23}
        data["labels"] = data["labels"].apply(
            lambda labels: tuple(label for label in labels if label not in excluded_labels)
        )

        data = data.rename(
            columns={
                "labels": ColumnNames.TARGET.value,
                "ru_text": ColumnNames.SOURCE.value,
            }
        )

        emotion_groups = {
            (1, 13, 17, 20): 1,
            (9, 16, 24, 25): 2,
            (14, 19): 3,
            (2, 3): 4,
            (27,): 7,
            (26,): 6,
        }
        data[ColumnNames.TARGET.value] = data[ColumnNames.TARGET.value].apply(
            lambda labels: next(
                (group for emotions, group in emotion_groups.items() if any(
                    label in labels for label in emotions
                )),
                8,
            )
        )
        data = data[data[ColumnNames.TARGET.value] != 8].copy()

        target_mapping = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5}
        data[ColumnNames.TARGET.value] = data[ColumnNames.TARGET.value].map(target_mapping)

        data[ColumnNames.SOURCE.value] = data[ColumnNames.SOURCE.value].apply(
            lambda text: re.sub(r"[^\w\s]", "", str(text).strip())
        )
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
        return (str(row[ColumnNames.SOURCE.value]),)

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
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_name, dtype=torch.float32
        ).to(self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)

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
        data_loader = DataLoader(
            self._dataset,
            batch_size=self._batch_size,
            collate_fn=lambda samples: samples,
        )
        predictions = []

        for sample_batch in data_loader:
            predictions.extend(self._infer_batch(sample_batch))

        targets = self._dataset.data[ColumnNames.TARGET.value].tolist()

        return pd.DataFrame(
            {
                ColumnNames.TARGET.value: targets,
                ColumnNames.PREDICTION.value: predictions,
            }
        )

    @torch.no_grad()
    def _infer_batch(self, sample_batch: Sequence[tuple[str, ...]]) -> list[str]:
        """
        Infer model on a single batch.

        Args:
            sample_batch (Sequence[tuple[str, ...]]): Batch to infer the model

        Returns:
            list[str]: Model predictions as strings
        """
        if self._model is None:
            return []

        texts = [str(sample[0]) for sample in sample_batch]
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        ).to(self._device)

        outputs = self._model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=-1)

        return [str(prediction.item()) for prediction in predictions]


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
        predictions = data[ColumnNames.PREDICTION.value].astype(str).tolist()
        targets = data[ColumnNames.TARGET.value].astype(str).tolist()

        result = {}
        for metric in self._metrics:
            metric_evaluate = load(str(metric))
            score = metric_evaluate.compute(
                predictions=predictions,
                references=targets,
                average="micro",
            )
            result.update(score)

        return result
