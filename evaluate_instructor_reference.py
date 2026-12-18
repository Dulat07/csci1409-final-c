"""Evaluate frozen instructor-demo checkpoints and reproduce scores from CSVs."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score

LABELS = list(range(5))
SEEDS = (42, 123, 2026)
REFERENCE = Path("data/reference/instructor_reference_reviews.csv")
PRED_DIR = Path("predictions")
MANIFEST = PRED_DIR / "reference_runs.json"
PRED_FIELDS = ["id", "language", "y_true", "y_pred"] + [f"p{label}" for label in LABELS]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def select_runs():
    experiments = read_rows(Path("experiments.csv"))
    expected = (
        [("LSTM", "scratch", seed) for seed in SEEDS]
        + [("DistilBERT", "fine_tuned", seed) for seed in SEEDS]
        + [("DistilBERT", "frozen", 42)]
    )
    runs = []
    for model, variant, seed in expected:
        candidates = [
            row for row in experiments
            if row["status"] == "completed" and row["model"] == model
            and row["variant"] == variant and int(row["seed"]) == seed
        ]
        if not candidates:
            raise ValueError(f"Missing completed run: {model}, {variant}, seed {seed}")
        selected = max(candidates, key=lambda row: float(row["val_macro_f1"]))
        runs.append({key: selected[key] for key in (
            "run_id", "model", "variant", "seed", "val_macro_f1", "device",
        )})
    return runs


def fixed_runs(saved_only):
    digest = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if manifest["reference_sha256"] != digest:
            raise ValueError("Reference data changed after the evaluation was fixed.")
        return manifest["runs"]
    if saved_only:
        raise FileNotFoundError("First run the reference evaluation.")
    runs = select_runs()
    MANIFEST.write_text(json.dumps({
        "data_role": "instructor_external_reference",
        "reference_sha256": digest, "runs": runs,
    }, indent=2), encoding="utf-8")
    return runs


def lstm_probabilities(run, reference):
    import torch
    from torch.utils.data import DataLoader
    from train_instructor_lstm import LSTMClassifier, ReviewDataset, collate_batch

    checkpoint = torch.load(
        Path("weights") / f"{run['run_id']}.pt", map_location="cpu", weights_only=True,
    )
    model = LSTMClassifier(
        len(checkpoint["vocab"]), checkpoint["embedding_dim"], checkpoint["hidden_dim"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    loader = DataLoader(
        ReviewDataset(reference, checkpoint["vocab"], checkpoint["max_length"]),
        batch_size=32, shuffle=False, collate_fn=collate_batch,
    )
    probabilities = []
    with torch.inference_mode():
        for inputs, lengths, _ in loader:
            probabilities.extend(model(inputs, lengths).softmax(dim=-1).tolist())
    return probabilities


def transformer_probabilities(run, reference, requested_device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train_instructor_transformer import get_device

    directory = Path("weights") / run["run_id"]
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    device = get_device(requested_device)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, attn_implementation="eager",
    ).to(device)
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(reference), 8):
            inputs = tokenizer(
                [row["text"] for row in reference[start:start+8]],
                padding=True, truncation=True, max_length=config["max_length"],
                return_tensors="pt",
            )
            inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
            logits = model(**inputs).logits
            probabilities.extend(logits.softmax(dim=-1).cpu().tolist())
    return probabilities


def check_predictions(rows, reference):
    actual = [(row["id"], row["language"], int(row["label"])) for row in reference]
    saved = [(row["id"], row["language"], int(row["y_true"])) for row in rows]
    if actual != saved:
        raise ValueError("Saved predictions do not correspond to the fixed reference dataset.")
    if any(int(row["y_pred"]) not in LABELS for row in rows):
        raise ValueError("Found an invalid saved prediction.")


def predict_or_load(run, reference, args):
    path = PRED_DIR / f"{run['run_id']}_reference.csv"
    if path.exists():
        rows = read_rows(path)
        check_predictions(rows, reference)
        return rows
    if args.saved_only:
        raise FileNotFoundError(path)
    print(f"Evaluating {run['run_id']}...", flush=True)
    if run["model"] == "LSTM":
        probabilities = lstm_probabilities(run, reference)
    else:
        probabilities = transformer_probabilities(run, reference, args.device)
    if len(probabilities) != len(reference):
        raise ValueError("Prediction count differs from reference count.")
    rows = []
    for review, scores in zip(reference, probabilities):
        prediction = max(LABELS, key=lambda label: scores[label])
        rows.append({
            "id": review["id"], "language": review["language"],
            "y_true": int(review["label"]), "y_pred": prediction,
            **{f"p{label}": f"{scores[label]:.8f}" for label in LABELS},
        })
    write_rows(path, PRED_FIELDS, rows)
    return rows


def score(rows):
    truth = [int(row["y_true"]) for row in rows]
    predictions = [int(row["y_pred"]) for row in rows]
    return {
        "n": len(rows),
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=LABELS, average="macro", zero_division=0),
    }


def metric_rows(run, rows):
    results = []
    for group in ("all", "ru", "kk", "mixed"):
        subset = rows if group == "all" else [row for row in rows if row["language"] == group]
        if len(subset) >= 20:
            results.append({**run, "language": group, **score(subset)})
        else:
            results.append({**run, "language": group, "n": len(subset)})
    return results


def save_confusion(run, rows):
    matrix = confusion_matrix(
        [int(row["y_true"]) for row in rows],
        [int(row["y_pred"]) for row in rows], labels=LABELS,
    )
    directory = Path("plots")
    directory.mkdir(exist_ok=True)
    name = f"{run['run_id']}_reference_confusion"
    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["actual/predicted", *LABELS])
        writer.writerows([label, *matrix[label].tolist()] for label in LABELS)
    fig, ax = plt.subplots(figsize=(5.3, 4.6))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False,
    )
    ax.set_title(f"{run['model']} / {run['variant']} / seed {run['seed']}")
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=150)
    plt.close(fig)


def summarize(metrics):
    rows = []
    for model, variant in (("LSTM", "scratch"), ("DistilBERT", "fine_tuned"), ("DistilBERT", "frozen")):
        for language in ("all", "ru", "kk", "mixed"):
            group = [
                row for row in metrics if row["model"] == model
                and row["variant"] == variant and row["language"] == language
                and "macro_f1" in row
            ]
            if not group:
                continue
            values = {
                "model": model, "variant": variant, "language": language,
                "n": group[0]["n"], "runs": len(group),
            }
            for key in ("accuracy", "macro_f1"):
                scores = [row[key] for row in group]
                values[f"mean_{key}"] = statistics.mean(scores)
                values[f"sd_{key}"] = statistics.stdev(scores) if len(scores) > 1 else ""
            rows.append(values)
    return rows


def save_errors(runs, predictions_by_run, reference):
    by_id = {row["id"]: row for row in reference}
    best = max(
        (run for run in runs if run["model"] == "DistilBERT" and run["variant"] == "fine_tuned"),
        key=lambda run: float(run["val_macro_f1"]),
    )
    errors = []
    for row in predictions_by_run[best["run_id"]]:
        if int(row["y_true"]) != int(row["y_pred"]):
            source = by_id[row["id"]]
            errors.append({
                "run_id": best["run_id"], "id": row["id"], "language": row["language"],
                "text": source["text"], "y_true": row["y_true"], "y_pred": row["y_pred"],
                "confidence": row[f"p{row['y_pred']}"], "source_url": source["source_url"],
            })
    write_rows(PRED_DIR / "reference_errors.csv", [
        "run_id", "id", "language", "text", "y_true", "y_pred", "confidence", "source_url",
    ], errors)
    print(f"Error examples for highest-validation fine-tuned model: {len(errors)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved-only", action="store_true", help="Recompute without model inference")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    PRED_DIR.mkdir(exist_ok=True)
    reference = read_rows(REFERENCE)
    runs = fixed_runs(args.saved_only)
    metrics = []
    predictions_by_run = {}
    for run in runs:
        rows = predict_or_load(run, reference, args)
        predictions_by_run[run["run_id"]] = rows
        metrics.extend(metric_rows(run, rows))
        if not args.saved_only:
            save_confusion(run, rows)
        result = score(rows)
        print(f"{run['run_id']}: accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}")

    write_rows(PRED_DIR / "reference_metrics.csv", [
        "run_id", "model", "variant", "seed", "val_macro_f1", "device", "language", "n", "accuracy", "macro_f1",
    ], metrics)
    summary = summarize(metrics)
    write_rows(PRED_DIR / "reference_summary.csv", [
        "model", "variant", "language", "n", "runs", "mean_accuracy", "sd_accuracy", "mean_macro_f1", "sd_macro_f1",
    ], summary)
    save_errors(runs, predictions_by_run, reference)
    print("\nREFERENCE TEST SUMMARY")
    for row in summary:
        if row["language"] == "all":
            sd = row["sd_macro_f1"]
            suffix = f" ± {sd:.4f}" if sd != "" else ""
            print(f"{row['model']} {row['variant']}: "
                  f"accuracy={row['mean_accuracy']:.4f}, "
                  f"macro-F1={row['mean_macro_f1']:.4f}{suffix}")


if __name__ == "__main__":
    main()
