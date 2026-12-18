"""
Laboratory work.

Working with Large Language Models.
"""

from pathlib import Path

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called
from typing import Iterable, Sequence

import evaluate
import pandas as pd
import torch
from datasets import load_dataset
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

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

        dataframe = load_dataset(self._hf_name, split="train").to_pandas()
        if not isinstance(dataframe, DataFrame):
            raise TypeError("Dataset is not pd.DataFrame")
        self._raw_data = dataframe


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

        num_samples = self._raw_data.shape[0]
        num_columns = self._raw_data.shape[1]

        num_duplicates = self._raw_data.duplicated().sum()

        num_empty = (self._raw_data.isnull() | (self._raw_data == "")).any(axis=1).sum()

        no_empty = self._raw_data[(self._raw_data.notna() & (self._raw_data != "")).all(axis=1)]

        min_len = no_empty["instruction"].str.len().min()
        max_len = no_empty["instruction"].str.len().max()

        return {
            "dataset_number_of_samples": int(num_samples),
            "dataset_columns": int(num_columns),
            "dataset_duplicates": int(num_duplicates),
            "dataset_empty_rows": int(num_empty),
            "dataset_sample_min_len": int(min_len),
            "dataset_sample_max_len": int(max_len),
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        data = self._raw_data[self._raw_data["category"] == "open_qa"].reset_index(drop=True)
        data = data.drop(columns=["context", "category", "__index_level_0__"])
        data = data.rename(
            columns={
                "instruction": ColumnNames.QUESTION.value,
                "response": ColumnNames.TARGET.value,
            }
        )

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

        return tuple([self._data.iloc[index][ColumnNames.QUESTION.value]])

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
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, padding_side="left")
        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_name, torch_dtype=torch.float32
        ).to(self._device)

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

        results = self._infer_batch((sample,))
        return results[0] if results else None

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """

        dataloader = DataLoader(self._dataset, batch_size=self._batch_size)
        all_predictions = []
        for batch in dataloader:
            decoded_batch = self._infer_batch(batch)
            all_predictions.extend(decoded_batch)
        targets = self._dataset.data[ColumnNames.TARGET.value]
        return pd.DataFrame(
            {ColumnNames.TARGET.value: targets, ColumnNames.PREDICTION.value: all_predictions}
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

        questions = list(sample_batch[0])
        tokens_list = self._tokenizer(
            questions,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_length,
        ).to(self._device)
        outputs = self._model.generate(**tokens_list, max_length=self._max_length)
        decoded = self._tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return [text[len(prompt) + 1 :] for text, prompt in zip(decoded, questions)]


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
        predictions_df = pd.read_csv(self._data_path, encoding="utf-8")

        results = {}

        predictions_list = predictions_df[ColumnNames.PREDICTION.value].tolist()
        references_list = predictions_df[ColumnNames.TARGET.value].tolist()

        for metric in self._metrics:
            if metric is Metrics.ROUGE:
                loaded_metric = evaluate.load(metric.value, seed=GLOBAL_SEED)
                result = loaded_metric.compute(
                    predictions=predictions_list,
                    references=references_list,
                    rouge_types=["rougeL"],
                )
                results[metric.value] = float(result["rougeL"])
            else:
                loaded_metric = evaluate.load(metric.value)
                result = loaded_metric.compute(
                    predictions=predictions_list,
                    references=references_list,
                )
                results[metric.value] = float(result[metric.value])
        return results
