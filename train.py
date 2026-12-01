import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from model import BASE, IMAGE_SIZE, MEAN, STD, PlantDiseaseDataset, PlantDiseaseModel, build_transforms


def read_manifest(name):
    path = BASE / "data" / "manifests" / f"{name}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loader(records, maps, train, args, force_unknown=False):
    dataset = PlantDiseaseDataset(
        records=records,
        class_to_idx=maps["class_to_idx"],
        crop_to_idx=maps["crop_to_idx"],
        transform=build_transforms(train=train),
        metadata_dropout=args.metadata_dropout if train else 0.0,
        force_unknown=force_unknown,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=args.num_workers > 0,
    )


@torch.no_grad()
def evaluate(model, loader, device, class_names, criterion=None):
    model.eval()
    loss_fn = criterion or nn.CrossEntropyLoss()
    losses = []
    true_labels = []
    predicted_labels = []
    for images, crops, labels in loader:
        images = images.to(device, non_blocking=True)
        crops = crops.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images, crops)
        losses.append(loss_fn(logits, labels).item())
        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(logits.argmax(dim=1).cpu().tolist())

    y_true = np.asarray(true_labels)
    y_pred = np.asarray(predicted_labels)
    labels = list(range(len(class_names)))
    metrics = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return metrics, report, matrix


def save_report_csv(report, class_names, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for name in class_names:
            values = report[name]
            writer.writerow([name, values["precision"], values["recall"], values["f1-score"], values["support"]])
        for name in ["macro avg", "weighted avg"]:
            values = report[name]
            writer.writerow([name, values["precision"], values["recall"], values["f1-score"], values["support"]])


def save_matrix_csv(matrix, class_names, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + class_names)
        for name, row in zip(class_names, matrix.tolist()):
            writer.writerow([name] + row)


def metric_row(name, values):
    return (
        f"| {name} | {values['accuracy']:.4f} | {values['precision_macro']:.4f} | "
        f"{values['recall_macro']:.4f} | {values['f1_macro']:.4f} | "
        f"{values['precision_weighted']:.4f} | {values['recall_weighted']:.4f} | "
        f"{values['f1_weighted']:.4f} |"
    )


def write_model_card(output_dir, config, data_summary, validation, test, test_unknown, best_epoch, history):
    counts = data_summary["counts"]
    card = f"""# Plant Disease Detection Model

## Model
- Architecture: EfficientNet-B0 image encoder pretrained on ImageNet-1K, fused with a learned crop-type embedding and a two-layer MLP classifier.
- Inputs: one leaf image (224x224 RGB) plus basic information as crop type. `unknown` is supported when crop type is not supplied.
- Output: 38 crop-disease classes, including healthy classes.
- Framework: PyTorch {torch.__version__}, torchvision, scikit-learn.
- Best epoch: {best_epoch}.

## Data source
- Dataset: PlantVillage color configuration, hosted at https://huggingface.co/datasets/mohanty/PlantVillage
- Original paper: Mohanty, Hughes, Salathe (2016), DOI 10.3389/fpls.2016.01419, https://pmc.ncbi.nlm.nih.gov/articles/PMC5032846/
- License: CC BY-SA 3.0.
- 38 classes, 14 crop species, 26 diseases.

## Splits and validation design
- Official Hugging Face train/test split retained as the starting point.
- Validation split created from the official training split by grouping on leaf ID, 15% of leaves per class, seed {config['seed']}.
- 243 test images whose leaf IDs overlapped train/val were removed to eliminate leaf-level leakage.
- Final counts: train {counts['train']:,}, validation {counts['val']:,}, test {counts['test']:,}.
- Verified leaf overlap counts after filtering: {data_summary['leaf_overlap_counts']}.

## Procedure
1. Downloaded the official `data.zip`, `color_train.txt`, `color_test.txt`, and `leaf-map.json`.
2. Extracted only color images and built CSV manifests with image path, class, crop, and leaf ID.
3. Created a leaf-grouped validation split and filtered leaked test records.
4. Applied random resized crop, horizontal/vertical flips, color jitter, and ImageNet normalization for training; resize, center crop, and normalization for evaluation.
5. Randomly replaced the supplied crop with `unknown` for {config['metadata_dropout']:.0%} of training samples so the model works with or without basic information.
6. Trained with AdamW, learning rate {config['lr']}, weight decay {config['weight_decay']}, label smoothing {config['label_smoothing']}, cosine learning-rate decay, batch size {config['batch_size']}, for {config['epochs']} epochs; best checkpoint selected by validation accuracy.
7. Loaded the best checkpoint and evaluated once on the held-out test set, and again with crop information forced to `unknown`.

## Metrics
Averaging: macro = unweighted mean over 38 classes; weighted = support-weighted mean.

| Split | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---:|---:|---:|---:|---:|---:|---:|
{metric_row('Validation', validation)}
{metric_row('Test', test)}
{metric_row('Test, crop unknown', test_unknown)}

Full per-class classification report: `classification_report_test.csv`.
Confusion matrix: `confusion_matrix_test.csv`.
Training history: `history.json`.

## Artifacts
- `plant_disease_model.pt`: model weights, label maps, configuration, and metrics.
- `label_maps.json`: class and crop index mappings.
- `metrics.json`: validation/test metrics and full reports.
- `predict.py`: CLI for inference on a new image.

## Example prediction
```bash
.venv/bin/python predict.py --image /path/to/leaf.jpg --crop Tomato
```
Supported crop values are listed in `label_maps.json`; omit `--crop` or pass `unknown` if not supplied.

## Limitations
PlantVillage images are controlled lab-style images on mostly uniform backgrounds. Real field images with varied lighting, backgrounds, and mixed symptoms may reduce accuracy. This model is a research aid, not a substitute for agronomist diagnosis.
"""
    (output_dir / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--metadata-dropout", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--output-dir", default="model")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    seed_everything(args.seed)
    torch.set_num_threads(8)
    device = select_device(args.device)
    output_dir = BASE / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    maps = json.loads((BASE / "data" / "label_maps.json").read_text(encoding="utf-8"))
    records = {name: read_manifest(name) for name in ["train", "val", "test"]}
    if args.max_train > 0:
        records["train"] = records["train"][: args.max_train]

    train_loader = make_loader(records["train"], maps, True, args)
    val_loader = make_loader(records["val"], maps, False, args)
    test_loader = make_loader(records["test"], maps, False, args)
    unknown_loader = make_loader(records["test"], maps, False, args, force_unknown=True)

    class_names = maps["class_names"]
    crop_names = maps["crop_names"]
    model = PlantDiseaseModel(len(class_names), len(crop_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    checkpoint_path = output_dir / "plant_disease_model.pt"
    best_accuracy = -1.0
    best_epoch = 0
    best_validation = None
    history = []
    start_epoch = 1

    if args.resume:
        resume_path = BASE / args.resume
        resumed = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(resumed["model_state_dict"])
        if "optimizer_state_dict" in resumed:
            optimizer.load_state_dict(resumed["optimizer_state_dict"])
        best_epoch = int(resumed.get("best_epoch", 0))
        best_validation = resumed.get("validation_metrics") or resumed.get("metrics", {}).get("validation")
        best_accuracy = float(best_validation["accuracy"]) if best_validation else -1.0
        history = resumed.get("history", [])
        history_path = output_dir / "history.json"
        if not history and history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        start_epoch = best_epoch + 1
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"resumed from epoch {best_epoch} at learning-rate schedule step {start_epoch - 1}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, crops, labels in train_loader:
            images = images.to(device, non_blocking=True)
            crops = crops.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images, crops)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_metrics = {
            "loss": running_loss / max(total, 1),
            "accuracy": correct / max(total, 1),
        }
        validation, _, _, = evaluate(model, val_loader, device, class_names, criterion)
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation})
        elapsed = time.time() - started
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"val_loss={validation['loss']:.4f} val_acc={validation['accuracy']:.4f} "
            f"val_f1={validation['f1_macro']:.4f} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_epoch = epoch
            best_validation = validation
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "class_names": class_names,
                    "crop_names": crop_names,
                    "crop_to_idx": maps["crop_to_idx"],
                    "config": {},
                    "best_epoch": epoch,
                    "validation_metrics": validation,
                    "history": history,
                },
                checkpoint_path,
            )
        scheduler.step()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, test_report, test_matrix = evaluate(model, test_loader, device, class_names)
    unknown_metrics, _, _ = evaluate(model, unknown_loader, device, class_names)

    config = {
        "architecture": "EfficientNet-B0 + crop embedding MLP",
        "backbone": "torchvision efficientnet_b0 IMAGENET1K_V1",
        "image_size": IMAGE_SIZE,
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "num_classes": len(class_names),
        "num_crops": len(crop_names),
        "embedding_dim": 32,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "metadata_dropout": args.metadata_dropout,
        "seed": args.seed,
        "device": str(device),
        "best_epoch": best_epoch,
    }
    checkpoint.update(
        {
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "metrics": {
                "validation": best_validation,
                "test": test_metrics,
                "test_unknown_crop": unknown_metrics,
            },
            "classification_report_test": test_report,
            "confusion_matrix_test": test_matrix.tolist(),
            "history": history,
        }
    )
    torch.save(checkpoint, checkpoint_path)

    data_summary = json.loads((BASE / "data" / "prepare_summary.json").read_text(encoding="utf-8"))
    metrics_bundle = {
        "config": config,
        "data": data_summary,
        "validation": best_validation,
        "test": test_metrics,
        "test_unknown_crop": unknown_metrics,
        "classification_report_test": test_report,
        "confusion_matrix_test": test_matrix.tolist(),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics_bundle, indent=2), encoding="utf-8")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output_dir / "label_maps.json").write_text(json.dumps(maps, indent=2), encoding="utf-8")
    save_report_csv(test_report, class_names, output_dir / "classification_report_test.csv")
    save_matrix_csv(test_matrix, class_names, output_dir / "confusion_matrix_test.csv")
    write_model_card(output_dir, config, data_summary, best_validation, test_metrics, unknown_metrics, best_epoch, history)

    print(json.dumps({"validation": best_validation, "test": test_metrics, "test_unknown_crop": unknown_metrics}, indent=2), flush=True)
    print(f"saved model and reports to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
