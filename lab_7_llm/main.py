"""
Laboratory work.

Working with Large Language Models.
"""

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called

import random
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import torch
from datasets import load_dataset
from evaluate import load
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from admin_utils.constants import GLOBAL_SEED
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
        raw_dataset = load_dataset(self._hf_name, split='test').to_pandas()
        if not isinstance(raw_dataset, pd.DataFrame):
            raise TypeError(f'pd.DataFrame was expected not: {type(raw_dataset)}')

        self._raw_data = raw_dataset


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
        data = self._raw_data.replace('', pd.NA)
        data = data.dropna(ignore_index=True)

        dataset_properties = {
            'dataset_number_of_samples': len(self._raw_data),
            'dataset_columns': len(self._raw_data.columns),
            'dataset_duplicates': self._raw_data.duplicated().sum(),
            'dataset_empty_rows': self._raw_data.isna().any(axis=1).sum(),
            'dataset_sample_min_len': data['en'].str.len().min(),
            'dataset_sample_max_len': data['en'].str.len().max()
        }

        return dataset_properties

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        data = self._raw_data.rename(columns={
            'en': ColumnNames.SOURCE.value, 
            'fr': ColumnNames.TARGET.value})
        data = data.drop_duplicates(ignore_index=True)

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
        return (self._data[ColumnNames.SOURCE.value].iloc[index],)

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
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = (AutoModelForSeq2SeqLM.from_pretrained(self._model_name, dtype=torch.float32)
                       .to(self._device).eval())


    @report_time
    def infer_sample(self, sample: tuple[str, ...]) -> str | None:
        """
        Infer model on a single sample.

        Args:
            sample (tuple[str, ...]): The given sample for inference with model

        Returns:
            str | None: A prediction
        """
        if not self._model:
            return None

        return self._infer_batch([sample])[0]

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """
        loader = DataLoader(
            self._dataset,
            batch_size=self._batch_size,
            shuffle=False
            )

        predictions = []
        for batch in loader:
            predictions.extend(self._infer_batch(batch))

        result = DataFrame({
            ColumnNames.TARGET.value: self._dataset.data[ColumnNames.TARGET.value],
            ColumnNames.PREDICTION.value: predictions
        })
        return result

    @torch.no_grad()
    def _infer_batch(self, sample_batch: Sequence[tuple[str, ...]]) -> list[str]:
        """
        Infer model on a single batch.

        Args:
            sample_batch (Sequence[tuple[str, ...]]): Batch to infer the model

        Returns:
            list[str]: Model predictions as strings
        """
        batch_texts = list(sample_batch[0])

        tokens = self._tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self._max_length
            ).to(self._device)

        output_ids = self._model.generate(**tokens, max_length=self._max_length)
        decoded = list(self._tokenizer.batch_decode(output_ids, skip_special_tokens=True))

        return decoded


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
        super().__init__(data_path=data_path, metrics=metrics)

    def run(self) -> dict:
        """
        Evaluate the predictions against the references using the specified metric.

        Returns:
            dict: A dictionary containing information about the calculated metric
        """
        random.seed(GLOBAL_SEED)
        torch.manual_seed(GLOBAL_SEED)
        result = {}

        data = pd.read_csv(self._data_path)

        references = data[ColumnNames.TARGET.value].to_list()
        predictions = data[ColumnNames.PREDICTION.value].to_list()

        if not self._metrics:
            raise ValueError('List with metrics is empty')

        for metric_enum in self._metrics:
            metric_name = metric_enum.value
            metric = load(metric_name)

            if metric_name == Metrics.BLEU.value:
                references = [[ref] for ref in references]
            metric_result = metric.compute(references=references, predictions=predictions)
            result[metric_name] = metric_result[metric_name]

        return result
