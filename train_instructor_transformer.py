"""Fine-tune multilingual DistilBERT for the instructor's external demo."""
import argparse
import csv
import json
import random
import shlex
import sys
import time
from functools import partial
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_instructor_lstm import LABELS, append_experiment, read_reviews

MODEL_NAME = "distilbert/distilbert-base-multilingual-cased"
MODEL_REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
LABEL_NAMES = ["very_negative", "negative", "neutral", "positive", "very_positive"]


def collate(rows, tokenizer, max_length):
    encoded = tokenizer(
        [row["text"] for row in rows], padding=True,
        truncation=True, max_length=max_length, return_tensors="pt",
    )
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    return encoded, labels


def move_inputs(encoded, device):
    return {name: tensor.to(device) for name, tensor in encoded.items()}


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    for inputs, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(**move_inputs(inputs, device)).logits
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * len(labels)
    return loss_sum / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    truth, predictions = [], []
    loss_sum = 0.0
    for inputs, labels in loader:
        logits = model(**move_inputs(inputs, device)).logits
        loss_sum += criterion(logits, labels.to(device)).item() * len(labels)
        truth.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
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
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title=f"DistilBERT — {run_id}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / f"{run_id}_loss.png", dpi=150)
    plt.close(fig)


def get_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def run(args):
    variant = "frozen" if args.freeze else "fine_tuned"
    run_id = f"transformer_{variant}_seed_{args.seed}_{uuid4().hex[:8]}"
    device = get_device(args.device)
    started = time.monotonic()
    record = {
        "run_id": run_id, "model": "DistilBERT", "variant": variant,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "max_length": args.max_length,
        "device": str(device), "status": "failed",
        "command": shlex.join(["python", Path(sys.argv[0]).name, *sys.argv[1:]]),
    }
    history = []
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cpu":
            torch.set_num_threads(2)

        train_rows = read_reviews(Path("data/reference/instructor_train.csv"))
        val_rows = read_reviews(Path("data/reference/instructor_validation.csv"))
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        collate_fn = partial(collate, tokenizer=tokenizer, max_length=args.max_length)

        train_loader = DataLoader(
            train_rows, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_rows, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, revision=MODEL_REVISION, num_labels=len(LABELS),
            id2label=dict(enumerate(LABEL_NAMES)),
            label2id={name: index for index, name in enumerate(LABEL_NAMES)},
            attn_implementation="eager",
        )
        if args.freeze:
            for parameter in model.base_model.parameters():
                parameter.requires_grad = False
        model.to(device)

        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        trainable_count = sum(parameter.numel() for parameter in trainable)
        record["notes"] = f"revision={MODEL_REVISION}; trainable_parameters={trainable_count}"
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, foreach=False)
        checkpoint = Path("weights") / run_id
        checkpoint.mkdir(parents=True, exist_ok=True)

        print(f"Device: {device} | Train: {len(train_rows)} | Validation: {len(val_rows)}", flush=True)
        print(f"Variant: {variant} | Seed: {args.seed} | Trainable parameters: {trainable_count:,}", flush=True)

        best_f1 = -1.0
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, accuracy, macro_f1 = validate(model, val_loader, criterion, device)
            history.append({
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                "val_accuracy": accuracy, "val_macro_f1": macro_f1,
            })
            print(f"Epoch {epoch:02d}: train_loss={train_loss:.4f} "
                  f"val_loss={val_loss:.4f} val_macro_f1={macro_f1:.4f}", flush=True)
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                record.update(best_epoch=epoch, val_accuracy=accuracy, val_macro_f1=macro_f1)
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
                (checkpoint / "run_config.json").write_text(json.dumps({
                    "model_name": MODEL_NAME, "revision": MODEL_REVISION,
                    "seed": args.seed, "variant": variant,
                    "max_length": args.max_length, "best_epoch": epoch,
                }, indent=2), encoding="utf-8")

        save_history(history, run_id)
        record["status"] = "completed"
        print(f"Best validation macro-F1: {best_f1:.4f} (epoch {record['best_epoch']})")
        print(f"Saved: {checkpoint} and plots/{run_id}_loss.*")

    except Exception as exc:
        record["notes"] = f"{record.get('notes', '')}; failure={type(exc).__name__}"
        if history:
            save_history(history, run_id)
        raise
    finally:
        record["duration_s"] = round(time.monotonic() - started, 3)
        append_experiment(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.00003)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--freeze", action="store_true")
    run(parser.parse_args())
