"""LSTM baseline for the external instructor demonstration."""
import argparse
import csv
import random
import re
import shlex
import sys
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

LABELS = list(range(5))
PAD_ID = 0
UNK_ID = 1
LOG_FIELDS = [
    "run_id", "model", "variant", "seed", "epochs", "batch_size",
    "learning_rate", "max_length", "device", "best_epoch",
    "val_accuracy", "val_macro_f1", "duration_s", "status", "notes", "command",
]


def tokenize(text):
    return re.findall(r"\w+|[!?]", text.casefold())


def read_reviews(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_vocab(rows):
    counts = Counter(token for row in rows for token in tokenize(row["text"]))
    vocab = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        vocab[token] = len(vocab)
    return vocab


class ReviewDataset(Dataset):
    def __init__(self, rows, vocab, max_length):
        self.samples = []
        for row in rows:
            tokens = tokenize(row["text"])[:max_length]
            ids = [vocab.get(token, UNK_ID) for token in tokens] or [UNK_ID]
            self.samples.append((torch.tensor(ids, dtype=torch.long), int(row["label"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_batch(samples):
    sequences, labels = zip(*samples)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    inputs = pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
    return inputs, lengths, torch.tensor(labels, dtype=torch.long)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden_dim, len(LABELS))

    def forward(self, inputs, lengths):
        embedded = self.embedding(inputs)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden[-1]))


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum = 0.0
    for inputs, lengths, labels in loader:
        optimizer.zero_grad()
        logits = model(inputs, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
    return loss_sum / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    loss_sum = 0.0
    truth, predictions = [], []
    for inputs, lengths, labels in loader:
        logits = model(inputs, lengths)
        loss_sum += criterion(logits, labels).item() * len(labels)
        truth.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())
    return (
        loss_sum / len(loader.dataset),
        accuracy_score(truth, predictions),
        f1_score(truth, predictions, labels=LABELS, average="macro", zero_division=0),
    )


def save_history(history, run_id):
    directory = Path("plots")
    directory.mkdir(exist_ok=True)
    with (directory / f"{run_id}_loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train_loss"] for row in history], label="Training")
    ax.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"LSTM — {run_id}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / f"{run_id}_loss.png", dpi=150)
    plt.close(fig)


def append_experiment(record):
    path = Path("experiments.csv")
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(record)


def run(args):
    run_id = f"lstm_seed_{args.seed}_{uuid4().hex[:8]}"
    started = time.monotonic()
    record = {
        "run_id": run_id, "model": "LSTM", "variant": "scratch",
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "max_length": args.max_length,
        "device": "cpu", "status": "failed",
        "command": shlex.join(["python", Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    history = []
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(2)

        train_rows = read_reviews(Path("data/reference/instructor_train.csv"))
        val_rows = read_reviews(Path("data/reference/instructor_validation.csv"))
        vocab = build_vocab(train_rows)
        train_data = ReviewDataset(train_rows, vocab, args.max_length)
        val_data = ReviewDataset(val_rows, vocab, args.max_length)
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), collate_fn=collate_batch,
        )
        val_loader = DataLoader(
            val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch,
        )

        model = LSTMClassifier(len(vocab))
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        print(f"Device: CPU | Train: {len(train_data)} | Validation: {len(val_data)}")
        print(f"Vocabulary: {len(vocab)} | Seed: {args.seed}")

        best_f1 = -1.0
        weights_dir = Path("weights")
        weights_dir.mkdir(exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, criterion, optimizer)
            val_loss, accuracy, macro_f1 = validate(model, val_loader, criterion)
            history.append({
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                "val_accuracy": accuracy, "val_macro_f1": macro_f1,
            })
            print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_macro_f1={macro_f1:.4f}")

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                record.update(best_epoch=epoch, val_accuracy=accuracy, val_macro_f1=macro_f1)
                torch.save({
                    "model_state_dict": model.state_dict(), "vocab": vocab,
                    "max_length": args.max_length, "embedding_dim": 64, "hidden_dim": 64,
                    "seed": args.seed, "best_epoch": epoch, "labels": LABELS,
                }, weights_dir / f"{run_id}.pt")

        save_history(history, run_id)
        record["status"] = "completed"
        print(f"Best validation macro-F1: {best_f1:.4f} (epoch {record['best_epoch']})")
        print(f"Saved: weights/{run_id}.pt and plots/{run_id}_loss.*")

    except Exception as exc:
        record["notes"] = type(exc).__name__
        if history:
            save_history(history, run_id)
        raise
    finally:
        record["duration_s"] = round(time.monotonic() - started, 3)
        append_experiment(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--max-length", type=int, default=64)
    run(parser.parse_args())
