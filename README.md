# Decodelabs Project 2: Iris Classification

A small, end-to-end machine-learning project that trains a K-Nearest Neighbors (KNN) classifier on the Iris dataset, evaluates it, and exposes it through an interactive Streamlit app.

## What it does

- Loads the Iris dataset bundled with scikit-learn; no dataset download is required.
- Splits the data into stratified training and test sets (80/20 by default).
- Fits a `StandardScaler` on the training data and applies it to both splits.
- Trains a KNN classifier and reports a confusion matrix and classification metrics.
- Provides a Streamlit interface for entering flower measurements and viewing a predicted species and class-vote proportions.

The four input features are sepal length, sepal width, petal length, and petal width (cm). The model predicts one of `setosa`, `versicolor`, or `virginica`.

## Requirements

- Python 3
- Packages listed in [`requirements.txt`](requirements.txt)

## Set up on Windows

Run these commands from the project directory:

```powershell
cd C:\Documents\Decodelabs\ai-classification-project
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Using the virtual environment's Python explicitly keeps Streamlit, pytest, and the project dependencies on the same interpreter.

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Adjust the four measurement sliders and select **Run Inference** to see the predicted species and KNN class-vote proportions.

## Train, evaluate, and test

Run the training script:

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Print the evaluation report:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Use `python -m pytest` rather than the standalone `pytest` command. This ensures pytest uses the selected Python interpreter and includes the project root on the import path.

## Project layout

```text
.
├── app.py                 # Streamlit interface and interactive inference
├── requirements.txt       # Python dependencies
├── src/
│   ├── data_loader.py     # Dataset loading, stratified split, and scaling
│   ├── train.py           # KNN training and K selection
│   └── evaluate.py        # Confusion matrix and classification report
└── tests/
    └── test_pipeline.py   # Data, scaling, and prediction tests
```

## Reproducibility and implementation notes

- The split is stratified and uses `random_state=42` by default.
- Scaling is fitted on training features only, preventing test data from influencing preprocessing.
- The Streamlit app trains the model when it starts and caches it for the running app process. It does not load or save a model artifact.
- `predict_proba` values are proportions of neighboring training labels. They are useful as a model output, but are not calibrated probabilities.

### K-selection limitation

The current `find_optimal_k` implementation in [`src/train.py`](src/train.py) selects `k` using error measured on the same data used to fit each candidate model. With KNN, `k=1` can achieve zero training error because each training point is its own nearest neighbor. This makes the current selection a simple educational baseline, not a reliable estimate of generalization performance. For a stronger model-selection procedure, use cross-validation on the training split and keep the test split untouched until final evaluation.