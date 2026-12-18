"""Fine-tune a pretrained Transformer on the ISEAR emotion dataset.

Uses a stratified train/validation/test split. Model selection is based on
validation macro-F1; the test set is evaluated only after training completes.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


SEED = 42


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path: Path) -> tuple[list[str], np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download ISEAR and pass its location "
            "using --data."
        )
    frame = pd.read_csv(path)
    if frame.shape[1] < 2:
        raise ValueError("Expected at least two columns: emotion label and text.")
    frame = frame.iloc[:, :2].copy()
    frame.columns = ["label", "text"]
    frame = frame.dropna(subset=["label", "text"])
    frame["label"] = frame["label"].astype(str).str.strip()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[
        frame["label"].ne("")
        & frame["text"].ne("")
        & ~frame["text"].str.contains(r"no\s*response", case=False, na=False)
    ]
    if frame.empty:
        raise ValueError("No usable examples remain after cleaning.")
    return frame["text"].tolist(), frame["label"].to_numpy()


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def evaluate(model, loader, device):
    model.eval()
    losses, predictions, targets = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            losses.append(output.loss.item())
            predictions.extend(output.logits.argmax(dim=1).cpu().tolist())
            targets.extend(batch["labels"].cpu().tolist())
    macro_f1 = f1_score(targets, predictions, average="macro", zero_division=0)
    accuracy = float(np.mean(np.asarray(predictions) == np.asarray(targets)))
    return float(np.mean(losses)), accuracy, macro_f1, predictions, targets


def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for emotion classification.")
    parser.add_argument("--data", type=Path, default=Path("data/isear.csv"))
    parser.add_argument("--output", type=Path, default=Path("transformer_artifacts"))
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        parser.error("--epochs and --batch-size must be positive; --max-length must be >= 8")

    set_seeds(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    texts, raw_labels = load_data(args.data)
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(raw_labels)
    indices = np.arange(len(texts))

    train_idx, remainder_idx = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        remainder_idx, test_size=0.50, random_state=SEED,
        stratify=labels[remainder_idx],
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    datasets = {
        "train": EmotionDataset([texts[i] for i in train_idx], labels[train_idx], tokenizer, args.max_length),
        "val": EmotionDataset([texts[i] for i in val_idx], labels[val_idx], tokenizer, args.max_length),
        "test": EmotionDataset([texts[i] for i in test_idx], labels[test_idx], tokenizer, args.max_length),
    }
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch_size)
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size)

    id2label = {i: name for i, name in enumerate(label_encoder.classes_)}
    label2id = {name: i for i, name in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_encoder.classes_),
        id2label=id2label,
        label2id=label2id,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_path = args.output / "best_model"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(output.loss.item())

        val_loss, val_accuracy, val_macro_f1, _, _ = evaluate(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        })
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={np.mean(batch_losses):.4f} | "
            f"val_macro_f1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation macro-F1 did not improve.")
                break

    # Reload the best validation-selected checkpoint before touching the test set.
    model = AutoModelForSequenceClassification.from_pretrained(best_path).to(device)
    test_loss, test_accuracy, test_macro_f1, predictions, targets = evaluate(
        model, test_loader, device
    )
    report = classification_report(
        targets,
        predictions,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        targets, predictions, labels=np.arange(len(label_encoder.classes_))
    )

    (args.output / "labels.json").write_text(
        json.dumps(label_encoder.classes_.tolist(), indent=2), encoding="utf-8"
    )
    (args.output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (args.output / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(matrix, index=label_encoder.classes_, columns=label_encoder.classes_).to_csv(
        args.output / "confusion_matrix.csv"
    )
    (args.output / "metrics.json").write_text(
        json.dumps({
            "model_name": args.model_name,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_macro_f1,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
            "seed": SEED,
            "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "device": str(device),
        }, indent=2),
        encoding="utf-8",
    )
    print(
        f"Test accuracy: {test_accuracy:.4f} | "
        f"test macro-F1: {test_macro_f1:.4f}"
    )
    print(f"Artifacts saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
