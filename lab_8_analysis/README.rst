.. _lab-8-analysis:

Laboratory work №8. LLM Analysis
================================

.. toctree::
    :maxdepth: 1
    :titlesonly:
    :caption: Full API

    lab_8_analysis.api.rst

**Python competencies required to complete this tutorial:**
    * working with Python classes, inheritance and methods;
    * working with pandas DataFrames;
    * using PyTorch Dataset and DataLoader abstractions;
    * loading pre-trained models and tokenizers with HuggingFace Transformers;
    * working with HuggingFace datasets;
    * running model inference and evaluating predictions with metrics.

**Model pipeline contains the following steps:**

    1. Downloading the chosen dataset from HuggingFace.
    2. Preprocessing dataset.
    3. Loading the chosen model and tokenizer.
    4. Retrieving dataset's properties.
    5. Get prediction for one sample from dataset.
    6. Get predictions for the whole dataset.
    7. Saving predictions.
    8. Estimating results with metric.
    9. Analyzing self-attention of one block, plotting a heatmap
       and reporting the top-3 strongest token pairs.
    10. Researching token importance: averaging attention over all layers
        and heads, removing the most important tokens from the inputs,
        re-running inference and measuring the metric drop.

Motivation and purpose
----------------------

In this laboratory work we will be introduced to Large Language Models
and learn how to apply them to solve different tasks.

**Large Language Model (LLM)** - is a deep-learning algorithm that
can perform a variety of Natural Language Processing tasks.

The life cycle of LLM encompasses several distinct phases,
from its inception to deployment and potential retraining.
However, let's look at the two main phases:

    1. **Training** - the phase when model learns from a labeled dataset,
       adjusting its internal parameters (weights and biases) based on
       the input data and corresponding target outputs. The ultimate goal
       of training is to enable the model to generalize well to unseen data,
       capturing underlying patterns and relationships within the training dataset.
    2. **Inference** - the phase that occurs after the model has been trained
       and is ready to make predictions on new, unseen data.
       During inference, the trained model takes input data and produces
       output predictions without further adjusting its internal parameters.

Thus, *training* a model requires a huge corpus of text,
usually hundreds of gigabytes of text collected from various sources.
This process is complex, computationally intensive and time-consuming.
At the same time, *inference* is less computationally intensive and
its goal is to provide fast and efficient response to queries.

**The primary purpose** of this laboratory work is to learn
how to apply LLMs to solve different tasks: Generation, Summarization, Classification,
Natural Language Inference and Neural Machine Translation.
We will not train models for the reasons outlined above,
but rather we will make inferences.

Technical solution
------------------

+------------------------------------+----------------------------------------+------+
|     Library / Module               | Description                            | Mark |
+====================================+========================================+======+
| `pandas                            | working with DataFrame                 | 4    |
| <https://pandas.pydata.org/        |                                        |      |
| docs/index.html>`__                |                                        |      |
+------------------------------------+----------------------------------------+------+
| `datasets                          | loading dataset from HuggingFace       | 4    |
| <https://huggingface.co/           |                                        |      |
| docs/datasets/index>`__            |                                        |      |
+------------------------------------+----------------------------------------+------+
| `torch <https://pytorch.org/>`__   | machine learning framework for working | 4    |
|                                    | with neural networks and tensors       |      |
+------------------------------------+----------------------------------------+------+
| `transformers                      | library providing easy                 | 4    |
| <https://huggingface.co/           | APIs to work with models               |      |
| docs/transformers/index>`__        |                                        |      |
+------------------------------------+----------------------------------------+------+
| `torch.utils.data.DataLoader       | batched inference of the whole dataset | 4    |
| <https://pytorch.org/docs/stable/  |                                        |      |
| data.html>`__                      |                                        |      |
+------------------------------------+----------------------------------------+------+
| `matplotlib                        | attention heatmap plotting             | 8    |
| <https://matplotlib.org/           |                                        |      |
| stable/>`__                        |                                        |      |
+------------------------------------+----------------------------------------+------+
| `evaluate                          | evaluating model performance           | 6    |
| <https://huggingface.co/           |                                        |      |
| docs/evaluate/index>`__            |                                        |      |
+------------------------------------+----------------------------------------+------+

.. important::

    - ``torch`` module version 2.14.1 needs to be installed using
      ``--extra-index-url https://download.pytorch.org/whl/cpu``
      in ``requirements.txt`` file.

    - ``transformers`` module version 5.20.1 needs to be installed.

Configuring model
-----------------

Model behavior is fully defined by a configuration file that is called ``settings.json``
and it is placed on the same level as ``main.py``.

+----------------------------+------------------------------------------------+--------------+
| Config parameter           | Description                                    | Type         |
+============================+================================================+==============+
| ``parameters``             |Set up parameters for laboratory work           | ``dict``     |
+----------------------------+------------------------------------------------+--------------+
| ``parameters.model``       |Name of the the chosen model                    | ``str``      |
+----------------------------+------------------------------------------------+--------------+
| ``parameters.dataset``     |Name of the dataset                             | ``str``      |
+----------------------------+------------------------------------------------+--------------+
| ``parameters.metrics``     |Name of the metrics used for the chosen task    | ``list[str]``|
+----------------------------+------------------------------------------------+--------------+
|``target_score``            |Desired mark for laboratory work                | ``int``      |
+----------------------------+------------------------------------------------+--------------+

To initialize settings, import Path from ``pathlib`` and LabSettings
``from core_utils.project.lab_settings``. See the intended settings instantiation:

.. code:: py

   current_path = Path(__file__).parent
   settings = LabSettings(current_path / "settings.json")

Assessment criteria
-------------------

You state your ambitions on the mark by editing ``target_score`` parameter in
``settings.json`` file.

Possible values are 4, 6, 8, and 10. For example, 6
would mean that you have made tasks for mark 6 and request mentors to check
if you can get it. See mark requirements and explanations below:

1. Desired mark **4**:
    1. ``pylint`` level: **5/10**.
    2. The script downloads the dataset and loads the model with its tokenizer.
    3. The script retrieves basic properties of the dataset.
    4. The script infers the model on one sample from the dataset
       and on the whole dataset.
2. Desired mark **6**:
    1. ``pylint`` level: **7/10**.
    2. All requirements for the mark **4**.
    3. The script analyzes the model properties.
    4. The script evaluates the model performance with the chosen metric.
3. Desired mark **8**:
    1. ``pylint`` level: **10/10**.
    2. All requirements for the mark **6**.
    3. The script analyzes the self-attention of one block on the probe
       text, saves the attention heatmap and returns the top-3 token pairs.
4. Desired mark **10**:
    1. ``pylint`` level: **10/10**.
    2. All requirements for the mark **8**.
    3. The script averages attention over all layers and heads on the probe
       text and reports the top-3 most important tokens (special tokens excluded).
    4. The script re-runs the dataset inference without these tokens, saves
       the ablated predictions and reports the metric drop.

Implementation tactics
----------------------

Stage 0. Start working on the laboratory work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start your implementation by selecting a model and a dataset you are going to use.
You can find all available model-dataset combinations
in the `table <https://docs.google.com/spreadsheets/d/1pTPETVp6rFywmMyuGVvTOuVcUNyQTJodzo-GMTw0z7Y/edit?gid=963029521#gid=963029521>`__.

.. note:: All logic for instantiating and using needed abstractions
          should be implemented in a ``main()`` function of a ``start.py`` module.

Implement the required classes and methods in the ``main.py`` module.

Use the ``start.py`` module to import these classes,
initialize the required objects and
demonstrate the laboratory pipeline in the ``main()`` function.

.. code:: py

   if __name__ == '__main__':
       main()

.. note:: You need to set the desired mark: 4, 6, 8 or 10 in the ``target_score`` field
          in the ``settings.json`` file. The higher the desired mark, the more
          number of tests run when checking your Pull Request.

.. note:: You cannot use the pipeline abstraction from the transformers library
          in this laboratory work.

Stage 1. Introduce importer abstraction: ``RawDataImporter``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

First of all, you need to import the chosen HuggingFace dataset.

To download your dataset inside your program you need to implement
:py:class:`lab_8_analysis.main.RawDataImporter` abstraction.

This class inherits from
:py:class:`core_utils.llm.raw_data_importer.AbstractRawDataImporter` abstraction,
which has the following internal attributes:

    * ``self._hf_name`` - string with the name of the HuggingFace dataset;
    * ``self._raw_data`` - downloaded pd.DataFrame.

.. important:: To get data from ``RawDataImporter`` abstraction, use
               :py:attr:`core_utils.llm.raw_data_importer.AbstractRawDataImporter.raw_data` property.

.. note:: Property is a method with a ``@property`` decorator
          that can be accessed like a field.

See the intended instantiation:

.. code:: py

    importer = RawDataImporter(settings.parameters.dataset)

where ``settings.parameters.dataset`` is the name of the HuggingFace dataset
written in ``settings.json`` file.

Stage 1.1. Download dataset
"""""""""""""""""""""""""""

Implement :py:meth:`lab_8_analysis.main.RawDataImporter.obtain` method
which allows to download dataset and fill ``self._raw_data`` attribute.

You have to use
`load_dataset() <https://huggingface.co/docs/datasets/v4.4.2/en
/package_reference/loading_methods#datasets.load_dataset>`__ function
from ``datasets`` module.

For example, to load the ``test`` split of a dataset, use:

.. code:: py

    dataset = load_dataset(
        self._hf_name,
        split="test"
    )

The ``self._hf_name`` attribute contains the name of the selected HuggingFace dataset.

The ``split`` parameter specifies which part of the dataset to load.
Use ``validation`` or ``test`` depending on the splits available in the
selected dataset and the instructions in its task card.

.. important:: In our laboratory work we are going to get predictions of the model,
               so you have to download ``validation`` or ``test`` split of the
               chosen dataset by filling the parameter ``split`` of
               the ``load_dataset()`` function. Also for some datasets you need
               to select a specific subset. You can always find out
               if you need to do this in the appropriate task card.

.. note:: Convert the downloaded dataset to a ``pandas.DataFrame``
          using the ``to_pandas()`` method and save it to ``self._raw_data``.
          If the resulting object is not an instance of ``pandas.DataFrame``,
          raise a ``TypeError``.

.. note:: ``obtain()`` method has ``@report_time`` decorator
          which you will also find in many other methods
          in this laboratory work. The purpose of this
          decorator is to log time spent on method execution.

Stage 2. Introduce preprocessor abstraction: ``RawDataPreprocessor``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before putting the dataset into the model we have to preprocess it.

To perform all needed preprocessing inside your program you need to implement
:py:class:`lab_8_analysis.main.RawDataPreprocessor` abstraction.

This class inherits from
:py:class:`core_utils.llm.raw_data_preprocessor.AbstractRawDataPreprocessor` abstraction,
which has the following internal attributes:

    * ``self._raw_data`` - downloaded pd.DataFrame;
    * ``self._data`` - preprocessed pd.DataFrame.

.. important:: To get processed data from ``RawDataPreprocessor`` abstraction, use
               :py:attr:`core_utils.llm.raw_data_preprocessor.AbstractRawDataPreprocessor.data` property.

See the intended instantiation:

.. code:: py

    preprocessor = RawDataPreprocessor(importer.raw_data)

where ``importer.raw_data`` is the property of the ``RawDataImporter`` class.

Stage 2.1. Preprocess dataset
"""""""""""""""""""""""""""""

Preprocessing the dataset before loading it into the model is an important step.
Data cleaning, label coding and more contribute to the quality and efficiency of the model,
allowing it to better extract patterns from the data.

Implement method
:py:meth:`lab_8_analysis.main.RawDataPreprocessor.transform`
which allows to preprocess dataset.

.. important:: You can find all needed preprocessing for your
               combination of model and dataset choosing appropriate task:

                   * `Classification <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_CLASSIFICATION.html>`__
                   * `Generation <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_GENERATION.html>`__
                   * `NLI <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_NLI.html>`__
                   * `Neural Machine Translation <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_NMT.html>`__
                   * `Summarization <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_SUMMARIZATION.html>`__

.. note:: According to preprocessing instructions in task cards,
          you should change column names. To do this use fields of the
          :py:class:`core_utils.llm.raw_data_preprocessor.ColumnNames` abstraction.

Follow the preprocessing instructions provided
in the appropriate task card for your selected model-dataset combination.

If the task card requires renaming columns,
use the corresponding values from the ColumnNames class instead of hardcoding column names.

Save your preprocessed dataset to ``self._data`` attribute.

Stage 3. Introduce dataset abstraction: ``TaskDataset``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To work with the model we will use PyTorch
`Dataset <https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset>`__ abstraction.
We convert ``pd.Dataframe`` to ``Dataset``, because in the next step
we will use PyTorch ``DataLoader`` abstraction, which will allow us
to efficiently load the data into the model's memory,
process it in batches and pass it to the model.

Implement :py:class:`lab_8_analysis.main.TaskDataset` abstraction
to convert ``pd.DataFrame`` to ``Dataset`` and override some methods.

This class inherits from ``torch.utils.data.Dataset`` abstraction,
which has one internal attribute:

    * ``self._data`` - ``pd.DataFrame`` with preprocessed data.

.. important:: When instantiating ``TaskDataset``
               abstraction in ``start.py`` module,
               limit the full ``pd.DataFrame`` you got
               from ``RawDataPreprocessor`` to the first 100 samples.

See the intended instantiation:

.. code:: py

    dataset = TaskDataset(preprocessor.data.iloc[: 100])

where ``preprocessor.data`` is the property of the ``RawDataPreprocessor`` class.

Stage 3.1. Get the dataset length
"""""""""""""""""""""""""""""""""

In the next two steps, we will override some methods
that will allow us to further work with PyTorch ``DataLoader`` abstraction.

Implement :py:meth:`lab_8_analysis.main.TaskDataset.__len__` method
which allows to get the number of items in dataset.
PyTorch ``DataLoader`` uses this method
to return the total number of samples in the dataset.

The PyTorch DataLoader uses this method
to determine how many samples are available for batching.

Stage 3.2. Retrieve an item from the dataset
""""""""""""""""""""""""""""""""""""""""""""

Implement :py:meth:`lab_8_analysis.main.TaskDataset.__getitem__` method
which allows to retrieve an item from the dataset by its index.

PyTorch ``DataLoader`` calls this method to retrieve data for each batch.
Implementing this method allows you to define how the data is retrieved
from the dataset and how it is structured.
The method should return a tuple containing the input text (source) required by the selected task.
The target column is not returned by __getitem__().
It remains available in the original DataFrame
through the data property
and is used later when constructing the predictions DataFrame.

Stage 3.3. Retrieve data
""""""""""""""""""""""""

Implement :py:attr:`lab_8_analysis.main.TaskDataset.data` property
which allows to access the preprocessed ``pd.DataFrame``.

Stage 4. Introduce model pipeline abstraction: :py:class:`lab_8_analysis.main.LLMPipeline`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now we are ready to load our model.

To initialize our model and infer it
on the whole dataset and one sample from it you need to implement
:py:class:`lab_8_analysis.main.LLMPipeline` abstraction.

This class inherits from
:py:class:`core_utils.llm.llm_pipeline.AbstractLLMPipeline` abstraction,
which has the following internal attributes:

    * ``self._model_name`` - a string with the model name;
    * ``self._model`` - the model instance;
    * ``self._dataset`` - ``Dataset`` instance;
    * ``self._device`` - a string with a device type (``cpu``);
    * ``self._tokenizer`` - the tokenizer instance suitable for your model;
    * ``self._batch_size`` - an integer with batch size;
    * ``self._max_length`` - an integer with maximum length of generated sequence.

.. note:: When loading a model and tokenizer, you will import special
          `Auto Classes <https://huggingface.co/docs/transformers/model_doc/auto>`__.
          However, for some models and tokenizers you can use special classes
          that are based on the architecture of the pre-trained model.
          You can find out which class you need to use
          through the ``architectures`` parameter of the model ``config`` object.
          Use the corresponding class from transformers,
          such as an AutoModelForSeq2SeqLM or AutoModelForSequenceClassification.
          Some architectures may require specific model classes instead of Auto Classes.
          Check the model documentation when necessary.

See the example instantiation (this is an example, but you need to obtain
it with ``from ... import ...``):

.. code:: py

    pipeline = lab_8_analysis.main.LLMPipeline(settings.parameters.model, dataset, max_length, batch_size, device)

where ``settings.parameters.model`` is the name of the model
written in ``settings.json`` and ``dataset`` is an instance of ``TaskDataset`` abstraction.

.. important:: All models must be loaded using 32-bit floating-point precision (FP32).

               Explicitly specify ``dtype=torch.float32`` when calling
               ``from_pretrained()``:

               .. code:: py

                   self._model = AutoModelForSeq2SeqLM.from_pretrained(
                       model_name,
                       dtype=torch.float32
                   )

               Apply this requirement to all model architectures supported
               in your implementation.

Stage 4.1. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stages 0 - 4.1, 5 and 6** are required to get the mark **4**.

Demonstrate loading of the chosen model and the chosen dataset
in the ``main()`` function of the ``start.py`` module.

As parameters for initialization of :py:class:`lab_8_analysis.main.LLMPipeline` abstraction,
use:

    * ``batch_size`` = GLOBAL_BATCH_SIZE_TEST;
    * ``max_length`` = GLOBAL_MAX_LENGTH;
    * ``device`` = DEVICE.

All these constants can be found in the ``admin_utils/constants.py`` file.

Stage 4.2. Analyze model properties
"""""""""""""""""""""""""""""""""""

Implement :py:meth:`lab_8_analysis.main.LLMPipeline.analyze_model` method.
Use ``torchinfo.summary`` to inspect the loaded model and return a dictionary
with ``input_shape``, ``embedding_size`` (model embedding dimension or maximum
positional embedding length, depending on the architecture), ``output_shape``,
``num_trainable_params``, ``vocab_size``, ``size`` (total size of model parameters in bytes)
and ``max_context_length``.
For ``max_context_length`` use the provided
``get_max_context_length(self._model_name)`` function from ``lab_8_analysis.helpers``.
For encoder-decoder models, pass both ``input_data`` and ``decoder_input_ids``
to ``torchinfo.summary``. Obtain the decoder configuration from ``config.decoder``
when it is available.

Call this method after creating ``pipeline`` in ``start.py`` and print the result.

.. important:: **Stage 4.2** is required to get the mark **6**.

Stage 5. Analyze the dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now the dataset is loaded, so let's find out what we are working with.

In general, analyzing the dataset before making predictions
allows you to understand its structure and quality
and to identify potential problems such as missing values or outliers.
This helps to better prepare your data,
improve the quality of the result and avoid mistakes at the inference stage.

Stage 5.1. Analyze dataset properties
"""""""""""""""""""""""""""""""""""""

We will start with analyzing your **raw** dataset.

Implement :py:meth:`lab_8_analysis.main.RawDataPreprocessor.analyze`
method which allows to analyze raw dataset.

Method should return a dictionary with the following dataset properties.

+-------------------------------+----------------------------------------+---------+
|    Name                       | Description                            | Type    |
+===============================+========================================+=========+
| ``dataset_number_of_samples`` | Number of samples in dataset           | ``int`` |
+-------------------------------+----------------------------------------+---------+
| ``dataset_columns``           | Number of columns in dataset           | ``int`` |
+-------------------------------+----------------------------------------+---------+
| ``dataset_duplicates``        | Number of duplicates in dataset        | ``int`` |
+-------------------------------+----------------------------------------+---------+
| ``dataset_empty_rows``        | Number of empty rows in dataset        | ``int`` |
+-------------------------------+----------------------------------------+---------+
| ``dataset_sample_min_len``    | Minimal length of the dataset sample   | ``int`` |
|                               | in ``source`` column(s)                |         |
+-------------------------------+----------------------------------------+---------+
| ``dataset_sample_max_len``    | Maximal length of the dataset sample   | ``int`` |
|                               | in ``source`` column(s)                |         |
+-------------------------------+----------------------------------------+---------+

The returned dictionary must contain all six properties listed above.

Use the raw dataset stored in ``self._raw_data``.
The sample length must be calculated using the source text
column(s) required by the selected task.

.. note:: **Why find the maximum and minimum dataset sample length?**
          If you are working with text, knowing the maximum sample length
          allows you to determine the maximum length of text your model can handle.
          This is important for correctly defining model parameters,
          such as the maximum length of the input sequence.
          While a minimum sample length may indicate the presence
          of incomplete or incorrect data.

.. important:: Before calculating minimal and maximal length of the dataset sample,
               exclude all rows containing at least one missing or empty value.
               Use the cleaned dataset for length calculations.

Stage 5.2. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stage 5** is required to get the mark **4**.

Demonstrate your dataset properties analysis
in the ``main()`` function of the ``start.py`` module.

Stage 6. Inference
~~~~~~~~~~~~~~~~~~

Stage 6.1. Infer one sample from dataset
""""""""""""""""""""""""""""""""""""""""

Implement method
:py:meth:`lab_8_analysis.main.LLMPipeline.infer_sample`,
which allows to infer one sample from dataset.

The method takes a single sample, tokenizes it,
runs the model to generate a prediction
and returns the prediction as a string.

.. note:: If the model is not defined, method returns **None**.

Stage 6.2. Infer dataset
""""""""""""""""""""""""

Implement method
:py:meth:`lab_8_analysis.main.LLMPipeline.infer_dataset`,
which allows to infer the dataset.

While iterating through dataset samples,
use PyTorch `Dataloader <https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader>`__.
It requires two parameters: ``dataset`` and ``batch_size``.

The DataLoader class provides efficient data loading
by allowing the user to load data in parallel using multiple CPU cores.
This can significantly reduce the data loading time,
especially for large datasets.

.. note:: When using tokenizer, set parameters
          ``padding=True``, ``truncation=True`` to handle sequences of different lengths.

Method returns ``pd.DataFrame`` with ``target`` and ``predictions`` columns.

- ``target`` — the reference answers from the dataset;
- ``predictions`` — the predictions generated by the model.

Stage 6.3. Infer batch
""""""""""""""""""""""

LLMs typically work with datasets with thousands of samples.
Consequently, iterating through these datasets one sample at a
time proves highly inefficient, particularly when considering
that each batch conceptually aligns with the inference on a single sample.

Also, you may have already noticed that
there is some duplication in methods
:py:meth:`lab_8_analysis.main.LLMPipeline.infer_sample`
and :py:meth:`lab_8_analysis.main.LLMPipeline.infer_dataset`.

To be able to eliminate all aforementioned problems
first you need to implement method
:py:meth:`lab_8_analysis.main.LLMPipeline._infer_batch`
which allows to infer a single batch.

.. note:: There are going to be a few peculiarities
         when implementing method for generation closed QA task.
         You can find them in `Generation <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_GENERATION.html>`__ task card.

.. important:: You have to rewrite ``infer_sample()`` and ``infer_dataset()`` methods
               so that these methods use ``_infer_batch()`` method.

Stage 6.4. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stage 6** is required to get the mark **4**.

Demonstrate model inference on one sample from the dataset and on the whole dataset
in the ``main()`` function of the ``start.py`` module.

.. note:: After dataset inference you have to save
          your predictions to ``dist/predictions.csv`` file in ``start.py``.

Stage 7. Introduce evaluation abstraction: ``TaskEvaluator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now that we have generated predictions, we can evaluate
the model's performance by comparing them with the reference answers.

To be able to evaluate the performance of the model
with appropriate metrics you need to implement
:py:class:`lab_8_analysis.main.TaskEvaluator` abstraction.

This class inherits from
:py:class:`core_utils.llm.task_evaluator.AbstractTaskEvaluator` abstraction,
which has the following internal attributes:

    * ``self._metrics`` - an instance of
      :py:class:`core_utils.llm.metrics.Metrics`
      that provides the metric used for evaluation;
    * ``self._data_path`` - the path to the ``predictions.csv`` file.

See the intended instantiation:

.. code:: py

    evaluator = TaskEvaluator(predictions_path, settings.parameters.metrics)

where ``predictions_path`` is a string with the path to the ``predictions.csv`` file,
``settings.parameters.metrics`` is the name of the suitable metric
written in ``settings.json`` file.

Stage 7.1. Evaluate model performance
"""""""""""""""""""""""""""""""""""""

Implement method
:py:meth:`lab_8_analysis.main.TaskEvaluator.run`
which allows to evaluate the predictions against the
references using the specified metric and returns the evaluation result.

.. note:: To evaluate model performance using special metric you have to use
         `load() <https://huggingface.co/docs/evaluate/main/
         en/package_reference/loading_methods#evaluate.load>`__ method from ``evaluate`` module.
         - ``evaluate.load()`` — loads the selected evaluation metric;
         - ``compute()`` — calculates the metric using the predictions
         and reference answers.

.. important:: There are some additional parameters for **Summarization** task
               which you can find in `Summarization <https://fipl-hse.github.io/docs/llm_2026/task_cards/TASK_SUMMARIZATION.html>`__ task card.

.. note:: To compute the metrics you have to use
          `compute() <https://huggingface.co/docs/datasets/v4.4.2/
          en/package_reference/main_classes#datasets.Metric.compute>`__
          method from ``evaluate`` module.

Stage 7.2. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stage 7** is required to get the mark **6**.

Demonstrate model performance evaluation
in the ``main()`` function of the ``start.py`` module.

Stage 8. Analyze model self-attention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Transformer-based models use self-attention to determine how much
each token in a sequence attends to other tokens.

For each token, the model computes attention weights over the tokens
in the sequence:

- **Query** represents the token whose attention distribution we examine.
- **Key** represents a token that the query token can attend to.
- **Attention weight** indicates the strength of the connection
  between a query token and a key token.

In this task, you will analyze one attention head in the first layer
of the model. You need to visualize its attention matrix as a heatmap
and report the **top-3 strongest query-key pairs**.

Attention over the text you provide is always computed in the tower that
*reads* this text. Models in the lab come in three shapes and they differ
only in which tower reads:

    +---------------------+--------------------------+----------------------------+
    | Shape               | Examples in the lab      | Tower that reads the text  |
    +=====================+==========================+============================+
    | encoder-only        | BERT, RoBERTa, DeBERTa   | the model itself           |
    +---------------------+--------------------------+----------------------------+
    | decoder-only        | GPT-Neo, Pythia, Llama   | the model itself           |
    +---------------------+--------------------------+----------------------------+
    | encoder-decoder     | Marian, T5               | ``model.get_encoder()``    |
    +---------------------+--------------------------+----------------------------+

An encoder-decoder model splits reading and writing in two towers, so its
decoder attention is about the output sequence, which does not exist in this
task (and running the whole encoder-decoder model on a single text is not
supported). The flag ``self._model.config.is_encoder_decoder`` separates
the last row from the first two, so the whole difference fits one line:

.. code:: py

    attention_model = (
        self._model.get_encoder() if self._model.config.is_encoder_decoder else self._model
    )

Everything after this line is the same for all three shapes.

Task constants live in ``admin_utils.constants``:

    * ``ATTENTION_PROBE_TEXT`` - the sentence to analyze;
    * ``ATTENTION_TOP_K`` - how many strongest pairs to report (3).

The module ``core_utils.llm.attention`` provides for this task:

    * ``ATTENTION_HEATMAP_PATH`` - the fixed path to the saved heatmap;
    * ``plot_attention_heatmap()`` - helper that draws the heatmap
      with word/subword token labels.

Implement method
:py:meth:`lab_8_analysis.main.LLMPipeline.analyze_attention`
with the following signature:

.. code:: py

    def analyze_attention(
        self,
        text: str = ATTENTION_PROBE_TEXT,
        layer: int = 0,
        head: int = 0,
    ) -> list[dict]:
        ...

The method takes the fixed probe text, the first layer and the first head.
It should:

1. Tokenize ``text`` without padding and move it to ``self._device``.
2. Switch the model to eager attention with ``set_attn_implementation("eager")``
   (the default sdpa/flash never expose the attention matrix, so every model
   needs this) and take the reading module: the one line from the note above.

   .. note:: The default SDPA and Flash Attention implementations
          do not expose the attention matrices required for this task.
          Therefore, you must use the ``eager`` implementation
          to obtain attention weights.

3. Run the forward pass with ``output_attentions=True`` and
   ``return_dict=True``.
4. Take one attention map:

   .. code:: py

       matrix = outputs.attentions[layer][0, head].detach().cpu()

   Each row corresponds to a query token, and each column
   corresponds to a key token.
   The result is a square torch matrix of shape ``[tokens_count, tokens_count]``.
5. Convert the input ids to tokens and save the heatmap with token labels:

   .. code:: py

       token_ids = inputs["input_ids"][0].detach().cpu().tolist()
       tokens = self._tokenizer.convert_ids_to_tokens(token_ids)
       plot_attention_heatmap(matrix, tokens, layer, head)

6. Find the ``ATTENTION_TOP_K`` strongest connections in the whole matrix:
   the 3 cells with the largest attention values. Sort them by attention
   in descending order; ties are broken by the smaller ``query_index``
   first and the smaller ``key_index`` second. Every pair is a dict
   with exactly these keys:

   +-----------------+-----------------------------------------------------------+
   | Key             | Description                                               |
   +=================+===========================================================+
   | ``query_index`` | Query token position in the tokenized sequence            |
   +-----------------+-----------------------------------------------------------+
   | ``query_token`` | Query token id: a number from ``input_ids``               |
   +-----------------+-----------------------------------------------------------+
   | ``query_text``  | Text of the vocabulary entry for ``query_token``          |
   +-----------------+-----------------------------------------------------------+
   | ``key_index``   | Key token position in the tokenized sequence              |
   +-----------------+-----------------------------------------------------------+
   | ``key_token``   | Key token id: a number from ``input_ids``                 |
   +-----------------+-----------------------------------------------------------+
   | ``key_text``    | Text of the vocabulary entry for ``key_token``            |
   +-----------------+-----------------------------------------------------------+
   | ``attention``   | Attention weight: the strength of the query-key link      |
   +-----------------+-----------------------------------------------------------+

   For the text use ``self._tokenizer.decode([id], skip_special_tokens=False)``.
   The list has exactly 3 dicts: one per top pair.
7. Return the list from the method: the only file artifact is the heatmap.

The full attention matrix is neither stored in the reference nor returned:
the method saves the heatmap and returns only the compact top-3 summary.

.. note:: The reference and the check always use ``layer=0``, ``head=0``.
          For every top pair the CI verifies the token positions,
          the token ids, their text representations and the attention
          strength (with a small numeric tolerance). The order of pairs
          in the returned list does not matter: they are compared as a set.

Stage 8.1. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stage 8** is required to get the mark **8**.

Call ``analyze_attention(layer=0, head=0)`` in the ``main()`` function of the ``start.py``
module after the baseline inference and evaluation blocks and print
the obtained top pairs.

Stage 9. Research token importance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The heatmap from Stage 8 shows what one attention head looks at.
The natural next question is: **which tokens are actually important
for the model quality?** In this stage you run a small research:

    1. Average the attention heatmaps over **all layers and all heads**.
    2. Find the most important tokens in the averaged map.
    3. Remove these tokens from the input sequences.
    4. Re-run the dataset inference without them and measure
       how much the metric drops.

A decrease in the evaluation metric after removing the selected tokens
suggests that these tokens may be important for the model's predictions.

Task constants live in ``admin_utils.constants``:

    * ``ATTENTION_PROBE_TEXT`` - the same probe sentence as in Stage 8;
    * ``TOKEN_IMPORTANCE_TOP_K`` - how many important tokens to report (3).

The module ``core_utils.llm.attention`` provides for this task:

    * ``TOKEN_IMPORTANCE_PATH`` - the fixed path to the saved importance chart;
    * ``plot_token_importance()`` - helper that draws a bar chart
      of token importance with word/subword token labels;

Stage 9.1. Find the most important tokens
"""""""""""""""""""""""""""""""""""""""""

Implement method
:py:meth:`lab_8_analysis.main.LLMPipeline.analyze_token_importance`
with the following signature:

.. code:: py

    def analyze_token_importance(
        self,
        text: str = ATTENTION_PROBE_TEXT,
        top_k: int = TOKEN_IMPORTANCE_TOP_K,
    ) -> list[dict]:
        ...

The method should:

1. Tokenize ``text`` and take the reading module exactly as in Stage 8
   (eager attention, ``model.get_encoder()`` for encoder-decoder models).
2. Run the forward pass with ``output_attentions=True`` and
   ``return_dict=True``.
3. Average the attention maps over **all layers and all heads**:

   .. code:: py

       averaged = torch.stack([layer[0] for layer in outputs.attentions]).mean(dim=(0, 1))

   The result is a square torch matrix of shape ``[tokens_count, tokens_count]``.
4. Compute the **received attention** of every token: the mean over the
   query axis, i.e. how much attention the token gets from all other tokens:

   .. code:: py

       received = averaged.mean(dim=0)

    The resulting vector contains one importance score per token
    in the input sequence.

5. Save the importance chart for **all** tokens of the sequence:

   .. code:: py

       token_ids = inputs["input_ids"][0].detach().cpu().tolist()
       tokens = self._tokenizer.convert_ids_to_tokens(token_ids)
       plot_token_importance(received, tokens)

6. Exclude special tokens (BOS/EOS/PAD and alike) from the ranking:

   .. code:: py

       special_mask = self._tokenizer.get_special_tokens_mask(
           token_ids, already_has_special_tokens=True
       )

7. Return the ``top_k`` non-special tokens with the highest received
   attention, sorted by importance descending; ties are broken by the
   smaller ``index`` first. Every token is a dict with exactly these keys:

   +----------------+----------------------------------------------------------+
   | Key            | Description                                              |
   +================+==========================================================+
   | ``index``      | Token position in the tokenized sequence                 |
   +----------------+----------------------------------------------------------+
   | ``token``      | Token id: a number from ``input_ids``                    |
   +----------------+----------------------------------------------------------+
   | ``text``       | Text of the vocabulary entry for ``token``               |
   +----------------+----------------------------------------------------------+
   | ``importance`` | Mean received attention in the averaged map              |
   +----------------+----------------------------------------------------------+

   For the text use ``self._tokenizer.decode([id], skip_special_tokens=False)``.
   The list has exactly 3 dicts: one per important token.

Stage 9.2. Infer the dataset without the important tokens
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""

Implement function
:py:func:`lab_8_analysis.main.remove_tokens_from_text` with the signature
``remove_tokens_from_text(text, tokenizer, token_ids, max_length) -> str``.
It should tokenize ``text`` with truncation to ``max_length``, remove every
occurrence of the given token ids and decode the remaining ids back to a string
without special tokens.

Implement method
:py:meth:`lab_8_analysis.main.LLMPipeline.infer_dataset_without_tokens`
with the following signature:

.. code:: py

    def infer_dataset_without_tokens(self, token_ids: list[int]) -> pd.DataFrame:
        ...

This procedure is called token ablation: selected tokens are removed
from the model inputs to investigate how their absence affects
the model's predictions.

The method repeats ``infer_dataset`` (``DataLoader`` with ``self._batch_size``,
predictions collected through ``_infer_batch``), but before inference every
source text of the batch is ablated with the function above:

.. code:: py

    ablated_text = remove_tokens_from_text(
        text, self._tokenizer, removed_ids, self._max_length
    )

The method returns ``pd.DataFrame`` with ``target`` and ``predictions`` columns,
where predictions are produced from the ablated inputs.

.. note:: Do not remove tokens from the ``target`` column:
          the references stay intact, only the model inputs change.

.. note:: The NER task is an exception: its target contains one tag
          for each word in the source text. If a word is removed
          from the input, its corresponding tag must also be removed
          to preserve the alignment between predictions and references.
          For all other tasks, keep the target column unchanged.

.. note:: Ablated inputs can make the model produce empty predictions
          (for example, in closed QA). When reading the predictions CSV
          in ``TaskEvaluator``, keep empty strings as strings
          (``read_csv(..., keep_default_na=False)``), otherwise the metric
          receives NaN instead of an empty answer.

Stage 9.3. Demonstrate the result in ``start.py``
"""""""""""""""""""""""""""""""""""""""""""""""""

.. important:: **Stage 9** is required to get the mark **10**.

In the ``main()`` function of the ``start.py`` module after the
attention analysis block:

    1. Call ``analyze_token_importance()`` and print the important tokens.
    2. Call ``infer_dataset_without_tokens()`` with the ids of these tokens
       and save the result to ``dist/predictions_ablated.csv``.
    3. Evaluate the ablated predictions with ``TaskEvaluator``
       and the same metrics as the baseline.
    4. Print the metric drop: baseline score minus ablated score.

.. note:: The reference and the check always use the probe text
          and ``TOKEN_IMPORTANCE_TOP_K``. For every important token the CI
          verifies the position, the token id, its text representation and
          the importance score (with a small numeric tolerance). The order
          of tokens in the returned list does not matter: they are compared
          as a set. The CI also evaluates ``dist/predictions_ablated.csv``
          and requires the ablated metric to match the reference ablated
          score, so removing the wrong tokens (or not removing them at all)
          fails the check.
