from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from dynamic_ensemble_train import (
    DEVICE,
    INFERENCE_DATASETS,
    _to_same_labels,
    build_model,
    build_test_loader,
    load_ensemble_checkpoint,
)
from tool.EER import compute_eer


DEFAULT_CHECKPOINT = Path(
    "checkpoints/cross_gap_moe/exp2/cross_gap_moe_router_circle_seed42/best.pt"
)
DEFAULT_OUTPUT_DIR = Path(
    "result/confusion_matrices/cross_gap_moe_router_circle_seed42"
)
CLASS_LABELS = ("Different speaker", "Same speaker")


def collect_scores_and_labels(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    model.eval()

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Evaluating", dynamic_ncols=True, leave=False):
            pair_labels, _, _, wav1, wav2, _, _ = batch
            labels = _to_same_labels(pair_labels).long().cpu().numpy()

            scores, _ = model(
                wav1.to(DEVICE, non_blocking=True),
                wav2.to(DEVICE, non_blocking=True),
                spec_aug=False,
            )

            if not np.isin(labels, (0, 1)).all():
                raise ValueError(f"Expected binary pair labels, got: {np.unique(labels)}")
            all_labels.append(labels)
            all_scores.append(scores.cpu().numpy())

    if not all_scores:
        raise ValueError("The test dataset produced no samples.")
    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    if np.unique(labels).size != 2:
        raise ValueError("EER threshold requires both same-speaker and different-speaker pairs.")
    return scores, labels


def build_confusion_matrix(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> np.ndarray:
    predictions = (scores >= threshold).astype(np.int64)
    confusion = np.zeros((2, 2), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion


def save_confusion_matrix(
    confusion: np.ndarray,
    dataset_key: str,
    output_path: Path,
) -> None:
    row_totals = confusion.sum(axis=1, keepdims=True)
    percentages = np.divide(
        confusion * 100.0,
        row_totals,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_totals != 0,
    )

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of pairs")
    axis.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        xlabel="Predicted label",
        ylabel="True label",
        title=dataset_key,
    )
    plt.setp(axis.get_xticklabels(), rotation=15, ha="right", rotation_mode="anchor")

    midpoint = confusion.max() / 2 if confusion.size else 0
    for row in range(2):
        for column in range(2):
            color = "white" if confusion[row, column] > midpoint else "black"
            axis.text(
                column,
                row,
                f"{confusion[row, column]:,}\n({percentages[row, column]:.1f}%)",
                ha="center",
                va="center",
                color=color,
            )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="svg", bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one SVG confusion matrix for each configured test dataset."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Model checkpoint file (defaults to best.pt from the requested run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated SVG files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {'Yes' if cuda_available else 'No'}")
    print(f"Inference device: {DEVICE}")
    if cuda_available and DEVICE.startswith("cuda"):
        print(f"CUDA device: {torch.cuda.get_device_name(torch.device(DEVICE))}")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = build_model()
    load_ensemble_checkpoint(model, args.checkpoint, DEVICE)
    model.eval()

    for dataset_name, dataset_variant in INFERENCE_DATASETS:
        dataset_key = f"{dataset_name}/{dataset_variant}"
        print(f"\nEvaluating {dataset_key}")
        scores, labels = collect_scores_and_labels(
            model,
            build_test_loader(dataset_name, dataset_variant),
        )
        eer, eer_threshold = compute_eer(scores, labels)
        confusion = build_confusion_matrix(scores, labels, eer_threshold)

        filename = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset_key) + ".svg"
        output_path = args.output_dir / filename
        save_confusion_matrix(confusion, dataset_key, output_path)
        print(f"EER: {eer:.4%} | EER threshold: {eer_threshold:.6f}")
        print(f"Confusion matrix [rows=true, columns=predicted]:\n{confusion}")
        print(f"Saved SVG: {output_path}")


if __name__ == "__main__":
    main()
