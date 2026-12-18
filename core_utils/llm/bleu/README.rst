Local BLEU metric
=================

This directory contains the BLEU metric used by ``evaluate.load()`` without accessing
the Hugging Face Hub. Importing ``core_utils.llm`` patches
``evaluate.loading.evaluation_module_factory()`` to redirect the ``bleu`` metric name
to this directory. This also works when laboratory code imported ``load`` directly
from ``evaluate`` before the patch was applied, so laboratory code continues to use
the standard interface unchanged.

Sources
-------

- ``bleu.py``: `BLEU source in Hugging Face Evaluate 0.4.6`_.
- ``tokenizer_13a.py``: `Tokenizer source in Hugging Face Evaluate 0.4.6`_.
- ``nmt_bleu.py``: `TensorFlow NMT source`_.
- ``LICENSE``: `Apache License 2.0`_.

The files are copied without changes to their executable code. The ``# From:`` comment
after the ``nmt_bleu`` import in ``bleu.py`` is removed because ``evaluate`` treats it
as an instruction to download the dependency. Removing it makes ``evaluate`` use the
local ``nmt_bleu.py`` instead.

.. _`BLEU source in Hugging Face Evaluate 0.4.6`:
   https://github.com/huggingface/evaluate/blob/v0.4.6/metrics/bleu/bleu.py
.. _`Tokenizer source in Hugging Face Evaluate 0.4.6`:
   https://github.com/huggingface/evaluate/blob/v0.4.6/metrics/bleu/tokenizer_13a.py
.. _`TensorFlow NMT source`:
   https://github.com/tensorflow/nmt/blob/master/nmt/scripts/bleu.py
.. _`Apache License 2.0`:
   https://github.com/huggingface/evaluate/blob/v0.4.6/LICENSE
