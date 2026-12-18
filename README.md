# Emotion Detection with a Bidirectional LSTM

A deep-learning NLP project that classifies short text into emotion categories using the ISEAR dataset. The current baseline is a stacked Bidirectional LSTM built with TensorFlow/Keras and spaCy preprocessing.

> **Reproducibility note:** this repository does not include the ISEAR dataset. No performance number is claimed here; run the experiment locally and use the generated test metrics when reporting results.

## What the project does

- Cleans the ISEAR text/label columns and removes empty or “No response” entries.
- Uses spaCy to lowercase and tokenize text.
- Trains a stacked Bi-LSTM classifier.
- Separates training, validation, and test data with stratification.
- Fits the vocabulary on the training partition only, preventing vocabulary leakage.
- Evaluates the held-out test set once and exports per-class metrics and a confusion matrix.

## Model

| Component | Configuration |
|---|---|
| Embedding | 50 dimensions |
| Spatial dropout | 0.3 |
| Bi-LSTM | 128 units, return sequences |
| Bi-LSTM | 64 units |
| Regularization | Batch normalization, dropout 0.5, L2 |
| Output | Softmax over emotion classes |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Sparse categorical cross-entropy |
| Early stopping | Validation loss, patience 5 |

## Setup

Python 3.10 or 3.11 is recommended. TensorFlow compatibility varies by operating system and Python version.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install numpy pandas spacy scikit-learn tensorflow
python -m spacy download en_core_web_sm
```

## Dataset

Obtain the ISEAR dataset separately and place the CSV at `data/isear.csv`. The training script expects:
- Column 1: emotion label
- Column 2: text

The script reads the first two columns, so the CSV may use different header names. Make sure you have permission to use and redistribute the dataset; it is intentionally not committed to this repository.

## Train and evaluate

From the repository root:

```bash
python model.py --data data/isear.csv --output artifacts
```

Optional arguments:

```bash
python model.py --data path/to/isear.csv --output artifacts --epochs 40 --batch-size 32
```

The split is 70% training, 15% validation, and 15% test. A fixed random seed (42) is used for reproducibility. The test partition is not used for early stopping or model selection.

## Generated artifacts

The `artifacts/` directory is created when training runs:

| File | Description |
|---|---|
| `best_model.keras` | Best model checkpoint selected by validation loss |
| `tokenizer.pkl` | Fitted Keras tokenizer |
| `labels.json` | Class order used by the model |
| `metrics.json` | Held-out test loss, accuracy, and experiment settings |
| `classification_report.json` | Per-class precision, recall, and F1-score |
| `confusion_matrix.csv` | Confusion matrix for error analysis |

Do not compare experiments using test metrics repeatedly. Use the validation set for model and hyperparameter selection, then reserve the test set for final reporting.


## Transformer experiment (DistilBERT)

A second, independent training pipeline fine-tunes a pretrained Transformer so its results can be compared with the Bi-LSTM baseline. It uses the same ISEAR CSV convention and a stratified 70/15/15 split.

Install the optional dependencies. Install PyTorch using the official selector for your operating system and hardware, then install the remaining packages:

```bash
pip install -r requirements-transformers.txt
```

Run the experiment:

```bash
python train_transformer.py --data data/isear.csv --output transformer_artifacts
```

Useful options:

```bash
python train_transformer.py --model-name distilbert-base-uncased --epochs 4 --batch-size 16 --max-length 256 --learning-rate 2e-5
```

The script selects the best checkpoint using **validation macro-F1**, applies early stopping, reloads that checkpoint, and evaluates the test set only at the end. It exports the fine-tuned model/tokenizer, training history, per-class classification report, confusion matrix, and test metrics to `transformer_artifacts/`.

For a fair comparison, run both pipelines against the same dataset version and split seed. Compare test macro-F1 and per-class F1 in addition to accuracy; do not tune either model against the test set. Transformer training downloads pretrained weights and may require a GPU for practical training speed. The first run requires an internet connection to download the model.

## Limitations and next steps

- Results depend on the exact ISEAR data version, preprocessing, and runtime environment.
- A random stratified split is used; for stronger comparisons, add repeated seeds or cross-validation.
- The model is a baseline, not a production emotion detector. Emotion labels are subjective and context-dependent; predictions should not be used to make consequential decisions about people.
- Useful future experiments include a TF-IDF + linear model baseline, pretrained transformer fine-tuning, calibration, and qualitative error analysis.

## Project structure

```text
Emotion-Detection/
├── data/                 # Local dataset (not tracked)
├── artifacts/            # Generated model and evaluation outputs
├── model.py              # Training and evaluation entry point
└── README.md
```
