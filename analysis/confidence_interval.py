"""
Bootstrap 95% confidence interval analysis for CrossGapEnsemble (cross_gap_moe).

Flow:
1. Score every trial pair of each requested test set once (scores cached to CSV).
2. For each trial, draw N_SAMPLES pairs WITH replacement and compute EER / minDCF.
3. Repeat N_TRIALS times, then report mean, std and the 95% CI range
   (t-interval over trials, plus the empirical 2.5/97.5 percentile range).
4. Save per-trial CSV, summary CSV and an SVG table (optionally with reference
   results from analysis/reference_results.json for comparison).

Adding a new test set: add one entry to DATASET_REGISTRY (a key of
DATASET_INFO["VoxCeleb1"]), or pass any such key on the command line.

Usage:
    python -m analysis.confidence_interval
    python -m analysis.confidence_interval --datasets Vox-O Vox-E --trials 10 --samples 1000

reference_results.json format (optional):
    [{"name": "Some Paper", "dataset": "Vox-O", "eer": 1.23, "min_dcf": 0.123}]
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from data.vox1_loader import PairwiseDataset as Vox1PairDataset
from model.disentangled_model.dynamic_ensemble import CrossGapEnsemble, ExpertCheckpointPaths
from params.param import DATASET_INFO, DEVICE
from tool.EER import ComputeErrorRates, ComputeMinDcf, compute_eer

warnings.filterwarnings("ignore", message=r".*torchaudio\.load_with_torchcodec.*", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*StreamingMediaDecoder has been deprecated.*", category=UserWarning)

mpl.rcParams["svg.fonttype"] = "none"

CKPT_PATH = Path("checkpoints/cross_gap_moe/exp2/cross_gap_moe_router_circle_seed42/best.pt")
MODEL_NAME = "CrossGapMoE (ours)"
SAME_LABEL_IS_ONE = True
P_TARGET = 0.01

N_TRIALS = 10
N_SAMPLES = 1000
RANDOM_SEED = 42
CONFIDENCE = 0.95

REFERENCE_JSON = Path("analysis/reference_results.json")
OUTPUT_DIR = Path("logs/cross_gap_moe/confidence_interval")


@dataclass(frozen=True)
class TestSet:
    corpus: str
    variant: str

    @property
    def name(self) -> str:
        return self.variant


# To add more test sets, append their DATASET_INFO[corpus] key here.
DATASET_REGISTRY: dict[str, TestSet] = {
    "Vox-O": TestSet("VoxCeleb1", "Vox-O"),
    # "Vox-E": TestSet("VoxCeleb1", "Vox-E"),
    # "Vox-H": TestSet("VoxCeleb1", "Vox-H"),
    # "Vox-CA5": TestSet("VoxCeleb1", "Vox-CA5"),
    # "Vox-CA10": TestSet("VoxCeleb1", "Vox-CA10"),
    # "Vox-CA15": TestSet("VoxCeleb1", "Vox-CA15"),
    # "Vox-CA20": TestSet("VoxCeleb1", "Vox-CA20"),
}
DEFAULT_DATASETS = ["Vox-O"]


def resolve_testset(key: str) -> TestSet:
    if key in DATASET_REGISTRY:
        return DATASET_REGISTRY[key]
    if key in DATASET_INFO["VoxCeleb1"] and isinstance(DATASET_INFO["VoxCeleb1"][key], dict):
        return TestSet("VoxCeleb1", key)
    raise KeyError(f"Unknown test set '{key}'. Register it in DATASET_REGISTRY or params/param.py.")


def build_loader(ts: TestSet) -> torch.utils.data.DataLoader:
    info = DATASET_INFO[ts.corpus][ts.variant]
    dataset = Vox1PairDataset(
        audio_dir=info["AUDIO_DIR"],
        audio_meta_dir=info["AUDIO_DATALIST"],
        audio_meta_csv_path=DATASET_INFO[ts.corpus]["AUDIO_META_DIR"],
    )
    return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)


def load_model(ckpt_path: Path, device: str) -> CrossGapEnsemble:
    model = CrossGapEnsemble(
        C=1024,
        feature_dim=192,
        router_hidden_dim=256,
        router_dropout=0.1,
        router_input_mode="embedding_diff",
        score_aggregation_mode="weighted",
        expert_ckpt_paths=ExpertCheckpointPaths(),
    ).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def score_testset(model: CrossGapEnsemble, ts: TestSet, device: str, cache_csv: Path) -> pd.DataFrame:
    """Score all pairs once; reuse the cache so bootstrap reruns are free."""
    if cache_csv.exists():
        print(f"[{ts.name}] 使用快取分數: {cache_csv}")
        return pd.read_csv(cache_csv)

    scores: list[float] = []
    labels: list[int] = []
    for batch in tqdm(build_loader(ts), desc=f"Scoring {ts.name}", dynamic_ncols=True):
        pair_labels, _, _, wav1, wav2, _, _ = batch
        s_final, _ = model(wav1.to(device), wav2.to(device), spec_aug=False, return_details=False)[:2]
        same = pair_labels.long() if SAME_LABEL_IS_ONE else 1 - pair_labels.long()
        scores.extend(s_final.detach().cpu().view(-1).tolist())
        labels.extend(same.view(-1).tolist())

    df = pd.DataFrame({"score": scores, "label": labels})
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    eer, _ = compute_eer(scores, labels)
    fnrs, fprs, thresholds = ComputeErrorRates(scores, labels.tolist())
    min_dcf, _ = ComputeMinDcf(fnrs, fprs, thresholds, p_target=P_TARGET, c_miss=1, c_fa=1)
    return float(eer) * 100.0, float(min_dcf)


def bootstrap(df: pd.DataFrame, n_trials: int, n_samples: int, seed: int) -> pd.DataFrame:
    scores = df["score"].to_numpy()
    labels = df["label"].to_numpy().astype(int)
    rng = np.random.default_rng(seed)

    rows = []
    for trial in range(1, n_trials + 1):
        # Redraw until both classes appear so EER is defined.
        while True:
            idx = rng.integers(0, len(scores), size=n_samples)
            if np.unique(labels[idx]).size == 2:
                break
        eer, dcf = compute_metrics(scores[idx], labels[idx])
        rows.append({"trial": trial, "eer": eer, "min_dcf": dcf})
    return pd.DataFrame(rows)


def interval(values: np.ndarray, confidence: float) -> dict:
    n = len(values)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    t = stats.t.ppf(0.5 + confidence / 2, df=n - 1) if n > 1 else 0.0
    lo_pct, hi_pct = np.percentile(values, [(1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100])
    return {
        "mean": mean,
        "std": std,
        "ci_low": mean - t * sem,
        "ci_high": mean + t * sem,
        "pct_low": float(lo_pct),
        "pct_high": float(hi_pct),
    }


def summarize(trials: pd.DataFrame, dataset: str, confidence: float) -> list[dict]:
    out = []
    for metric in ("eer", "min_dcf"):
        out.append({"dataset": dataset, "metric": metric, **interval(trials[metric].to_numpy(), confidence)})
    return out


def load_references(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_table(summary: pd.DataFrame, refs: list[dict], output_path: Path, confidence: float) -> None:
    pct = int(round(confidence * 100))
    header = ["Method", "Dataset", "EER (%)", f"EER {pct}% CI", "minDCF", f"minDCF {pct}% CI"]
    rows: list[list[str]] = []
    highlight: list[int] = []

    for ds in summary["dataset"].unique():
        e = summary[(summary.dataset == ds) & (summary.metric == "eer")].iloc[0]
        d = summary[(summary.dataset == ds) & (summary.metric == "min_dcf")].iloc[0]
        highlight.append(len(rows))
        rows.append(
            [
                MODEL_NAME,
                ds,
                f"{e['mean']:.2f}",
                f"[{e['ci_low']:.2f}, {e['ci_high']:.2f}]",
                f"{d['mean']:.4f}",
                f"[{d['ci_low']:.4f}, {d['ci_high']:.4f}]",
            ]
        )
        for r in refs:
            if r.get("dataset") != ds:
                continue
            eer, dcf = r.get("eer"), r.get("min_dcf")
            rows.append(
                [
                    str(r["name"]),
                    ds,
                    "-" if eer is None else f"{eer:.2f}",
                    "-",
                    "-" if dcf is None else f"{dcf:.4f}",
                    "-",
                ]
            )

    fig_h = 0.5 * (len(rows) + 2)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    table.auto_set_column_width(list(range(len(header))))
    for c in range(len(header)):
        table[0, c].set_facecolor("#2f4b7c")
        table[0, c].set_text_props(color="white", fontweight="bold")
    for r in highlight:
        for c in range(len(header)):
            table[r + 1, c].set_facecolor("#e8f0fe")
            table[r + 1, c].set_text_props(fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap 95% CI analysis")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--ckpt", type=Path, default=CKPT_PATH)
    parser.add_argument("--confidence", type=float, default=CONFIDENCE)
    parser.add_argument("--refs", type=Path, default=REFERENCE_JSON)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    print(f"Device: {DEVICE} | torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    testsets = [resolve_testset(k) for k in args.datasets]
    model = None
    summary_rows: list[dict] = []
    args.out.mkdir(parents=True, exist_ok=True)

    for ts in testsets:
        cache_csv = args.out / f"scores_{ts.name}.csv"
        if model is None and not cache_csv.exists():
            model = load_model(args.ckpt, DEVICE)
            print(f"Model parameters on: {next(model.parameters()).device}")
        df = score_testset(model, ts, DEVICE, cache_csv)

        trials = bootstrap(df, args.trials, args.samples, args.seed)
        trials.to_csv(args.out / f"trials_{ts.name}.csv", index=False)
        summary_rows.extend(summarize(trials, ts.name, args.confidence))

        print(f"\n[{ts.name}] 總配對數 {len(df)}，每次重複抽取 {args.samples} 筆，共 {args.trials} 次")
        print(trials.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out / "ci_summary.csv", index=False)
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    plot_table(summary, load_references(args.refs), args.out / "ci_table.svg", args.confidence)
    print(f"\n✓ 結果已儲存至 {args.out}")


if __name__ == "__main__":
    main()
