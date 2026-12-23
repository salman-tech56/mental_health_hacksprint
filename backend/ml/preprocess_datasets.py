"""Preprocess and inspect GoEmotions, DAIR.AI Emotion, and EmpatheticDialogues datasets.

Uses the exact same `clean_text` function from `app.preprocessing` that the FastAPI
backend uses at inference time, preventing train/serve skew.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.preprocessing import clean_text  # noqa: E402

RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DAIR_LABEL_MAP = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


def load_goemotions_emotions() -> List[str]:
    path = RAW_DIR / "goemotions_emotions.txt"
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def process_goemotions() -> Dict[str, Any]:
    print("=== Processing GoEmotions ===")
    emotions = load_goemotions_emotions()
    stats: Dict[str, Any] = {
        "name": "GoEmotions (Google Research)",
        "num_labels": len(emotions),
        "labels": emotions,
        "task_type": "multi-label classification",
        "splits": {},
    }

    all_label_counts = np.zeros(len(emotions), dtype=int)
    seen_texts_by_split: Dict[str, set] = {}

    for split in ("train", "dev", "test"):
        path = RAW_DIR / f"goemotions_{split}.tsv"
        df = pd.read_csv(path, sep="\t", header=None, names=["text", "labels", "id"], quoting=3)
        raw_rows = len(df)
        missing_rows = int(df["text"].isna().sum() + df["labels"].isna().sum())
        df = df.dropna(subset=["text", "labels"]).copy()
        df["clean_text"] = df["text"].astype(str).apply(clean_text)
        empty_after_clean = int((df["clean_text"].str.len() < 2).sum())
        df = df[df["clean_text"].str.len() >= 2].copy()

        # Deduplicate exact (clean_text, labels) within split
        before_dedup = len(df)
        df = df.drop_duplicates(subset=["clean_text", "labels"]).copy()
        dup_removed = before_dedup - len(df)

        # Parse multi-label comma-separated indices
        def valid_labels(raw_lbl: Any) -> str:
            parts = [p.strip() for p in str(raw_lbl).split(",") if p.strip().isdigit()]
            valid = sorted({int(p) for p in parts if 0 <= int(p) < len(emotions)})
            return ",".join(str(x) for x in valid)

        df["label_indices"] = df["labels"].apply(valid_labels)
        df = df[df["label_indices"].str.len() > 0].copy()

        # Multi-label stats
        n_labels_per_row = df["label_indices"].apply(lambda s: len(s.split(",")))
        multi_label_count = int((n_labels_per_row > 1).sum())
        split_label_counts = np.zeros(len(emotions), dtype=int)
        for s in df["label_indices"]:
            for idx in s.split(","):
                split_label_counts[int(idx)] += 1
        all_label_counts += split_label_counts

        seen_texts_by_split[split] = set(df["clean_text"].tolist())
        out_path = PROCESSED_DIR / f"goemotions_{split}.csv"
        df[["id", "text", "clean_text", "label_indices"]].to_csv(out_path, index=False)

        stats["splits"][split] = {
            "raw_rows": raw_rows,
            "missing_rows": missing_rows,
            "empty_after_clean": empty_after_clean,
            "duplicates_removed": dup_removed,
            "final_rows": len(df),
            "multi_label_rows": multi_label_count,
            "multi_label_pct": round(100.0 * multi_label_count / max(1, len(df)), 2),
            "avg_labels_per_row": round(float(n_labels_per_row.mean()), 3),
        }
        print(f"  {split}: {raw_rows} -> {len(df)} rows (multi-label: {stats['splits'][split]['multi_label_pct']}%)")

    # Cross-split overlap diagnostic
    stats["train_test_text_overlap"] = len(seen_texts_by_split["train"] & seen_texts_by_split["test"])
    stats["train_dev_text_overlap"] = len(seen_texts_by_split["train"] & seen_texts_by_split["dev"])
    stats["label_distribution"] = {
        emotions[i]: int(all_label_counts[i]) for i in range(len(emotions))
    }
    stats["top_5_labels"] = sorted(
        stats["label_distribution"].items(), key=lambda x: x[1], reverse=True
    )[:5]
    stats["bottom_5_labels"] = sorted(
        stats["label_distribution"].items(), key=lambda x: x[1]
    )[:5]
    return stats


def process_dair() -> Dict[str, Any]:
    print("\n=== Processing DAIR.AI Emotion ===")
    stats: Dict[str, Any] = {
        "name": "DAIR.AI Emotion (HuggingFace)",
        "num_labels": len(DAIR_LABEL_MAP),
        "labels": list(DAIR_LABEL_MAP.values()),
        "task_type": "single-label multi-class classification",
        "splits": {},
    }
    all_counts: Dict[str, int] = {v: 0 for v in DAIR_LABEL_MAP.values()}

    for split in ("train", "validation", "test"):
        path = RAW_DIR / f"dair_emotion_{split}.parquet"
        df = pd.read_parquet(path)
        raw_rows = len(df)
        missing_rows = int(df["text"].isna().sum() + df["label"].isna().sum())
        df = df.dropna(subset=["text", "label"]).copy()
        df["clean_text"] = df["text"].astype(str).apply(clean_text)
        df["emotion"] = df["label"].astype(int).map(DAIR_LABEL_MAP)
        df = df.dropna(subset=["emotion"]).copy()
        empty_after_clean = int((df["clean_text"].str.len() < 2).sum())
        df = df[df["clean_text"].str.len() >= 2].copy()

        before_dedup = len(df)
        df = df.drop_duplicates(subset=["clean_text", "emotion"]).copy()
        dup_removed = before_dedup - len(df)

        for emo, cnt in df["emotion"].value_counts().items():
            all_counts[str(emo)] = all_counts.get(str(emo), 0) + int(cnt)

        out_path = PROCESSED_DIR / f"dair_{split}.csv"
        df[["text", "clean_text", "label", "emotion"]].to_csv(out_path, index=False)

        stats["splits"][split] = {
            "raw_rows": raw_rows,
            "missing_rows": missing_rows,
            "empty_after_clean": empty_after_clean,
            "duplicates_removed": dup_removed,
            "final_rows": len(df),
        }
        print(f"  {split}: {raw_rows} -> {len(df)} rows (dups removed: {dup_removed})")

    stats["label_distribution"] = all_counts
    return stats


def _read_ed_csv(path: Path) -> pd.DataFrame:
    """EmpatheticDialogues uses `_comma_` escaping in raw CSV; parse robustly."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline().strip().split(",")
        n_cols = len(header)
        idx_map = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.rstrip("\n\r").split(",")
            if len(parts) < 6:
                continue
            conv_id = parts[idx_map.get("conv_id", 0)]
            utt_idx = parts[idx_map.get("utterance_idx", 1)]
            context = parts[idx_map.get("context", 2)]
            prompt = parts[idx_map.get("prompt", 3)].replace("_comma_", ",")
            utterance = parts[idx_map.get("utterance", 5)].replace("_comma_", ",")
            if utt_idx == "1":  # speaker's first turn paired with situation prompt
                rows.append(
                    {
                        "conv_id": conv_id,
                        "context_emotion": context.strip().lower(),
                        "prompt": prompt.strip(),
                        "utterance": utterance.strip(),
                    }
                )
    return pd.DataFrame(rows)


def process_empathetic_dialogues() -> Dict[str, Any]:
    print("\n=== Processing EmpatheticDialogues ===")
    ed_dir = RAW_DIR / "empatheticdialogues"
    if not ed_dir.exists():
        return {"status": "unavailable"}

    stats: Dict[str, Any] = {
        "name": "EmpatheticDialogues (Meta/Facebook Research)",
        "task_type": "32-class nuanced emotional situation classification",
        "splits": {},
    }
    all_emotions: Dict[str, int] = {}
    valid_emotions = None

    for split in ("train", "valid", "test"):
        path = ed_dir / f"{split}.csv"
        if not path.exists():
            continue
        df = _read_ed_csv(path)
        raw_rows = len(df)
        df = df.dropna(subset=["context_emotion", "prompt", "utterance"]).copy()
        df["combined_text"] = (df["prompt"].astype(str) + " " + df["utterance"].astype(str)).apply(clean_text)
        df = df[df["combined_text"].str.len() >= 5].copy()
        df = df[df["context_emotion"].str.match(r"^[a-z_]+$")].copy()

        # Keep only the 32 genuine EmpatheticDialogues emotion labels learned from train counts
        if valid_emotions is None:
            vc = df["context_emotion"].value_counts()
            valid_emotions = set(vc[vc >= 100].index.tolist())
        df = df[df["context_emotion"].isin(valid_emotions)].copy()

        before_dedup = len(df)
        df = df.drop_duplicates(subset=["conv_id"]).copy()
        dup_removed = before_dedup - len(df)

        for emo, cnt in df["context_emotion"].value_counts().items():
            all_emotions[str(emo)] = all_emotions.get(str(emo), 0) + int(cnt)

        out_path = PROCESSED_DIR / f"empathetic_{split}.csv"
        df[["conv_id", "context_emotion", "prompt", "utterance", "combined_text"]].to_csv(out_path, index=False)

        stats["splits"][split] = {
            "raw_first_turn_rows": raw_rows,
            "duplicates_removed": dup_removed,
            "final_rows": len(df),
        }
        print(f"  {split}: {raw_rows} -> {len(df)} unique conversations")

    stats["num_labels"] = len(all_emotions)
    stats["labels"] = sorted(all_emotions.keys())
    stats["label_distribution"] = dict(sorted(all_emotions.items()))
    return stats


def main() -> int:
    all_stats = {
        "goemotions": process_goemotions(),
        "dair_emotion": process_dair(),
        "empathetic_dialogues": process_empathetic_dialogues(),
    }
    stats_path = PROCESSED_DIR / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nSaved dataset stats -> {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
