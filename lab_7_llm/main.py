"""
Laboratory work.

Working with Large Language Models.
"""

import csv
from pathlib import Path

# pylint: disable=too-few-public-methods, undefined-variable, too-many-arguments, super-init-not-called
from typing import Iterable, Sequence

import pandas as pd
import torch
from datasets import load_dataset
from evaluate import load
from pandas import DataFrame
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from admin_utils.constants import GLOBAL_SEED
from core_utils.llm.llm_pipeline import AbstractLLMPipeline
from core_utils.llm.metrics import Metrics
from core_utils.llm.raw_data_importer import AbstractRawDataImporter
from core_utils.llm.raw_data_preprocessor import AbstractRawDataPreprocessor, ColumnNames
from core_utils.llm.task_evaluator import AbstractTaskEvaluator
from core_utils.llm.time_decorator import report_time

torch.manual_seed(GLOBAL_SEED)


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
        raw_dataset = load_dataset(self._hf_name, split="validation").to_pandas()
        if not isinstance(raw_dataset, pd.DataFrame):
            raise TypeError("Installed dataset is not pd.DataFrame")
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
        rd_copy = self._raw_data.copy()
        rd_copy['answers'] = rd_copy['answers'].astype('str')

        len_context = rd_copy[ColumnNames.CONTEXT.value].str.len().to_list()
        len_question = rd_copy[ColumnNames.QUESTION.value].str.len().to_list()

        n_empty_rows = sum(self._raw_data.isna().any(axis=1))
        self._raw_data = self._raw_data.dropna()
        return {
            "dataset_number_of_samples": rd_copy.shape[0],
            "dataset_columns": rd_copy.shape[1],
            "dataset_duplicates": sum(rd_copy.duplicated()),
            "dataset_empty_rows": n_empty_rows,
            "dataset_sample_min_len": min(len_context + len_question),
            "dataset_sample_max_len": max(len_context + len_question)
        }

    @report_time
    def transform(self) -> None:
        """
        Apply preprocessing transformations to the raw dataset.
        """
        dataset = self._raw_data[[ColumnNames.QUESTION.value, ColumnNames.CONTEXT.value, 'answers']]
        dataset.rename(columns={'answers': ColumnNames.TARGET.value}, inplace=True)

        dataset[ColumnNames.TARGET.value] = dataset[ColumnNames.TARGET.value].apply(
            lambda x: x.get('text')[0])

        self._data = dataset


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
        return tuple(self._data[[ColumnNames.QUESTION.value,
                                 ColumnNames.CONTEXT.value]].iloc[index].to_list())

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
        super().__init__(
            model_name=model_name,
            dataset=dataset,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            )

        self._model = AutoModelForQuestionAnswering.from_pretrained(
            self._model_name).to(self._device).eval()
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
        return self._infer_batch([tuple([sample[0]]), tuple([sample[1]])])[0]

    @report_time
    def infer_dataset(self) -> pd.DataFrame:
        """
        Infer model on a whole dataset.

        Returns:
            pd.DataFrame: Data with predictions
        """
        dataset_loader = DataLoader(
            dataset=self._dataset,
            batch_size=self._batch_size,
            drop_last=False)
        preds = []
        for batch in dataset_loader:
            preds += self._infer_batch(batch)
        return pd.DataFrame(
            {
                ColumnNames.TARGET.value: self._dataset.data[ColumnNames.TARGET.value],
                ColumnNames.PREDICTION.value: preds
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
        inputs = self._tokenizer(
            text=sample_batch[0],
            text_pair=sample_batch[1],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self._max_length,
            ).to(self._device)

        if self._model is None:
            raise RuntimeError("Model is not initialized")
        outputs = self._model(**inputs)

        answers_start = [torch.argmax(start_logits) for start_logits in outputs.start_logits]
        answers_end = [torch.argmax(end_logits) + 1 for end_logits in outputs.end_logits]
        batch_preds = []
        for i, start in enumerate(answers_start):
            tokens = self._tokenizer.convert_ids_to_tokens(
                ids=inputs['input_ids'][i][start:answers_end[i]])
            batch_preds.append(self._tokenizer.convert_tokens_to_string(tokens))
        return batch_preds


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
        if not list(self._metrics):
            raise ValueError("No metrics specified for evaluation")
        with open(self._data_path, mode='r', encoding='utf-8') as file:
            csv_reader = csv.DictReader(file)
            predictions = []
            references = []
            for i, row in enumerate(csv_reader):
                idx = str(i)
                predictions.append(
                    {
                        'prediction_text': row.get(ColumnNames.PREDICTION.value, ""),
                        'id': idx
                    }
                )
                references.append(
                    {
                        'answers': {
                            'answer_start': [0],
                            'text': [row.get(ColumnNames.TARGET.value, "")]
                        },
                        'id': idx
                    }
                )
        results = {}
        for metric in self._metrics:
            metric_instance = load(metric.value)
            metric_results = metric_instance.compute(predictions=predictions,
                                                     references=references)
            metric_name = str(metric)
            metric_value = metric_results["f1"]
            results[metric_name] = metric_value
        return results
