set -ex

echo $1

if [[ "$1" == "public" ]]; then
  DIRS_TO_CHECK=(
    "admin_utils"
    "core_utils"
    "seminars"
    "lab_7_llm"
    "lab_8_analysis"
  )
else
  DIRS_TO_CHECK=(
    "admin_utils"
    "core_utils"
    "seminars"
    "lab_7_llm"
    "lab_8_analysis"
    "lab_9_sft"
    "reference_lab_classification"
    "reference_lab_classification_sft"
    "reference_lab_generation"
    "reference_lab_nli"
    "reference_lab_nli_sft"
    "reference_lab_nmt"
    "reference_lab_nmt_sft"
    "reference_lab_ner"
    "reference_lab_ner_sft"
    "reference_lab_open_qa"
    "reference_lab_summarization"
    "reference_lab_summarization_sft"
  )
fi

if [ -d "venv" ]; then
    echo "Taking Python from venv"
    source venv/bin/activate
    which python
else
    echo "Taking Python from global environment"
    which python
    sed -i '' 's/^USE_VENV = True$/USE_VENV = False/' /usr/local/anaconda3/envs/_venv/lib/python3.13/site-packages/quality_control/constants.py
fi

export PYTHONPATH=$(pwd)

if [[ "$1" != "public" ]]; then
  autoflake -vv .

  fiplconfig.generate_labs_stubs
fi

python -m black "${DIRS_TO_CHECK[@]}"

isort .

if [[ "$1" == "public" ]]; then
  fiplconfig.check_lint --repository-type public
else
  python -m pylint "${DIRS_TO_CHECK[@]}"
fi

rm -rf .mypy_cache
mypy "${DIRS_TO_CHECK[@]}"

python -m flake8 "${DIRS_TO_CHECK[@]}"

if [[ "$1" != "public" ]]; then
  # python admin_utils/uml/uml_diagrams_builder.py

  pydoctest --config pydoctest.json

  fiplconfig.check_doc8

  fiplconfig.check_requirements

  if [[ "$1" != "public" ]]; then
    rm -rf dist
    sphinx-build -b html -W --keep-going -n . dist -c admin_utils
  fi

  python -m pytest -m "mark10 and lab_7_llm"
  python -m pytest -m "mark10 and lab_8_analysis"
  python -m pytest -m "mark10 and lab_9_sft"
fi
