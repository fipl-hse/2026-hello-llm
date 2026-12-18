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
from torch.utils.data import DataLoader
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

        ds = load_dataset(self._hf_name, split='validation')
        ds = ds.to_pandas()

        if not isinstance(ds, pd.DataFrame):
            raise TypeError(f'Downloaded dataset is  {type(ds)}, must be pd.DataFrame,')

        print('Dataset imported!')

        self._raw_data = ds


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

        number_of_samples = len(self._raw_data)
        number_of_columns = len(self._raw_data.columns)
        number_of_duplicates = int(self._raw_data.duplicated().sum())

        number_of_empty = int(self._raw_data.isnull().all(axis=1).sum())

        lengths = self._raw_data['comment_text'].str.len().dropna()

        min_sample = int(lengths.min())
        max_sample = int(lengths.max())

        return {
            "dataset_number_of_samples": number_of_samples,
            "dataset_columns": number_of_columns,
            "dataset_duplicates": number_of_duplicates,
            "dataset_empty_rows": number_of_empty,
            "dataset_sample_min_len": min_sample,
            "dataset_sample_max_len": max_sample
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        df = self._raw_data.copy()

        df = df.drop(columns=['id', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate'])
        df = df.rename(columns={
            'toxicity': ColumnNames.TARGET.value,
            'comment_text': ColumnNames.SOURCE.value
        })
        df = df.reset_index(drop=True)

        print('Dataset preprocessed!')

        self._data = df


class TaskDataset(torch.utils.data.Dataset):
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

        return tuple(self._data.iloc[index])

    @property
    def data(self) -> pd.DataFrame:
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
        super().__init__(model_name=model_name,
                         dataset=dataset,
                         max_length=max_length,
                         batch_size=batch_size)

        self._device = device
        self._model = AutoModelForSequenceClassification.from_pretrained(self._model_name,
                                                                         device_map=self._device)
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

        predictions = self._infer_batch([(sample[0],)])
        print(type(predictions[0]))

        return predictions[0]

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """

        data_loader = DataLoader(
            dataset=self._dataset,
            batch_size=self._batch_size
        )

        predictions = []
        targets = []

        for sample_batch in data_loader:
            predictions.extend(self._infer_batch(sample_batch))

            targets.extend(sample_batch[1].tolist())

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

        if self._model is None:
            return []
        texts = sample_batch[0]

        inputs = self._tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt"
        )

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

    def run(self) -> dict:
        """
        Evaluate the predictions against the references using the specified metric.

        Returns:
            dict: A dictionary containing information about the calculated metric
        """
