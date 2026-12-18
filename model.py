"""Train and evaluate the ISEAR emotion classifier.

The test set is held out until the final evaluation. The tokenizer is fitted
only on the training partition to avoid vocabulary leakage.
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import (
    BatchNormalization,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    LSTM,
    SpatialDropout1D,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


SEED = 42
MAX_LENGTH = 100
MAX_WORDS = 30_000


def set_seeds(seed: int = SEED) -> None:
    """Set Python, NumPy and TensorFlow seeds for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_and_clean_data(filepath: Path) -> tuple[list[str], np.ndarray]:
    """Read the first two CSV columns as emotion labels and text."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found: {filepath}. Download ISEAR and pass its CSV path "
            "with --data."
        )

    frame = pd.read_csv(filepath)
    if frame.shape[1] < 2:
        raise ValueError("Expected at least two columns: emotion label and text.")

    frame = frame.iloc[:, :2].copy()
    frame.columns = ["label", "text"]
    frame = frame.dropna(subset=["label", "text"])
    frame["label"] = frame["label"].astype(str).str.strip()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[
        frame["text"].ne("")
        & ~frame["text"].str.contains(r"no\s*response", case=False, na=False)
    ]
    if frame.empty:
        raise ValueError("No usable rows remain after cleaning the dataset.")

    return frame["text"].tolist(), frame["label"].to_numpy()


def preprocess_texts(texts: list[str], nlp) -> list[str]:
    """Lowercase and remove punctuation/whitespace using batched spaCy."""
    cleaned = []
    for doc in nlp.pipe(texts, batch_size=64):
        tokens = [
            token.text.lower()
            for token in doc
            if not token.is_punct and not token.is_space
        ]
        cleaned.append(" ".join(tokens))
    return cleaned


def build_model(vocab_size: int, num_classes: int) -> Sequential:
    model = Sequential(
        [
            tf.keras.Input(shape=(MAX_LENGTH,)),
            Embedding(input_dim=vocab_size, output_dim=50),
            SpatialDropout1D(0.3),
            Bidirectional(
                LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
            ),
            Bidirectional(LSTM(64, dropout=0.3, recurrent_dropout=0.3)),
            BatchNormalization(),
            Dropout(0.5),
            Dense(
                num_classes,
                activation="softmax",
                kernel_regularizer=tf.keras.regularizers.l2(0.001),
            ),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the ISEAR emotion classifier.")
    parser.add_argument("--data", type=Path, default=Path("data/isear.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    set_seeds()
    args.output.mkdir(parents=True, exist_ok=True)

    texts, raw_labels = load_and_clean_data(args.data)
    labels = LabelEncoder()
    encoded_labels = labels.fit_transform(raw_labels)

    # Split before fitting the tokenizer. Stratification preserves class ratios.
    train_texts, temp_texts, y_train, y_temp = train_test_split(
        texts, encoded_labels, test_size=0.30, random_state=SEED,
        stratify=encoded_labels,
    )
    val_texts, test_texts, y_val, y_test = train_test_split(
        temp_texts, y_temp, test_size=0.50, random_state=SEED,
        stratify=y_temp,
    )

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    train_texts = preprocess_texts(train_texts, nlp)
    val_texts = preprocess_texts(val_texts, nlp)
    test_texts = preprocess_texts(test_texts, nlp)

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    def encode(items: list[str]) -> np.ndarray:
        sequences = tokenizer.texts_to_sequences(items)
        return pad_sequences(sequences, maxlen=MAX_LENGTH, padding="post")

    x_train, x_val, x_test = map(encode, (train_texts, val_texts, test_texts))

    model = build_model(
        vocab_size=min(len(tokenizer.word_index) + 1, MAX_WORDS),
        num_classes=len(labels.classes_),
    )
    best_model_path = args.output / "best_model.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate exactly once on the untouched test partition.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    probabilities = model.predict(x_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(labels.classes_)),
        target_names=labels.classes_,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_test, predictions, labels=np.arange(len(labels.classes_))
    )

    with (args.output / "tokenizer.pkl").open("wb") as file:
        pickle.dump(tokenizer, file)
    (args.output / "labels.json").write_text(
        json.dumps(labels.classes_.tolist(), indent=2), encoding="utf-8"
    )
    (args.output / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        matrix, index=labels.classes_, columns=labels.classes_
    ).to_csv(args.output / "confusion_matrix.csv")
    (args.output / "metrics.json").write_text(
        json.dumps(
            {
                "test_loss": float(test_loss),
                "test_accuracy": float(test_accuracy),
                "seed": SEED,
                "max_length": MAX_LENGTH,
                "max_words": MAX_WORDS,
                "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Evaluation artifacts saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
