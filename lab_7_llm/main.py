"""
Laboratory work.

Working with Large Language Models.
"""

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import torch
from datasets import load_dataset
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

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
        raw_data = load_dataset(self._hf_name, split="train").to_pandas()
        if not isinstance(raw_data, pd.DataFrame):
            raise TypeError("Downloaded dataset is not DataFrame")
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
        text_columns = [column for column in self._raw_data.columns if column != "messages"]
        raw_data = self._raw_data.copy()
        raw_data[text_columns] = raw_data[text_columns].replace("", pd.NA)
        raw_data["messages"] = raw_data["messages"].apply(
            lambda x: pd.NA if isinstance(x, str) and x == "" else x
        )
        not_empty = raw_data.dropna()
        prompt_len = not_empty["prompt"].str.len()
        messages_len = not_empty["messages"].astype(str).str.len()
        return {
            "dataset_number_of_samples": len(self._raw_data),
            "dataset_columns": self._raw_data.shape[1],
            "dataset_duplicates": int(self._raw_data.astype(str).duplicated().sum()),
            "dataset_empty_rows": len(raw_data) - len(not_empty),
            "dataset_sample_min_len": int(min(prompt_len.min(), messages_len.min())),
            "dataset_sample_max_len": int(max(prompt_len.max(), messages_len.max())),
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        data = self._raw_data[self._raw_data["category"] == "Closed QA"]
        data = data[["prompt", "messages"]]
        data["messages"] = data["messages"].apply(lambda x: f"{x}")
        data = data.rename(columns={"prompt": ColumnNames.QUESTION.value})
        data = data.reset_index(drop=True)
        parts = data["messages"].str.split(", 'role': 'user'}", expand=True)
        data[ColumnNames.CONTEXT.value] = parts[0].str.split("'content': ", n=1).str[1].str[1:-1]
        data[ColumnNames.TARGET.value] = (
            parts[1]
            .str.split("'content': ", n=1)
            .str[1]
            .str.rsplit(", 'role': 'assistant'", n=1)
            .str[0]
            .str[1:-1]
        )
        data[ColumnNames.QUESTION.value] = (
            data[ColumnNames.QUESTION.value].str.split("\n\n", n=1).str[0]
        )
        data[ColumnNames.CONTEXT.value] = (
            data[ColumnNames.CONTEXT.value].str.split("\\n\\n", n=1, regex=False).str[1]
        )
        self._data = data.drop(columns=["messages"])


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
        return (str(row[ColumnNames.QUESTION.value]), str(row[ColumnNames.CONTEXT.value]))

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
        self._model = AutoModelForQuestionAnswering.from_pretrained(model_name, dtype=torch.float32)
        self._model.to(self._device)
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
        question, context = sample
        return self._infer_batch([(question,), (context,)])[0]

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """
        dataloader = DataLoader(self._dataset, batch_size=self._batch_size)
        predictions = []
        for batch in dataloader:
            predictions.extend(self._infer_batch(batch))
        return pd.DataFrame(
            {
                ColumnNames.TARGET.value: self._dataset.data[ColumnNames.TARGET.value],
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
            raise ValueError("Model is not initialized")
        pairs = list(zip(*sample_batch))
        inputs = self._tokenizer(
            pairs, padding=True, truncation=True, max_length=self._max_length, return_tensors="pt"
        ).to(self._device)
        outputs = self._model(**inputs)
        starts = outputs.start_logits.argmax(dim=1)
        ends = outputs.end_logits.argmax(dim=1)

        answers = []
        for i in range(len(pairs)):
            answer_ids = inputs["input_ids"][i][starts[i]: ends[i] + 1]
            answers.append(self._tokenizer.decode(answer_ids, skip_special_tokens=True))
        return answers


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
