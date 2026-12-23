# GoEmotions, DAIR.AI Emotion, and EmpatheticDialogues dataset acquisition script.
# Downloads genuine public datasets directly into backend/data/raw/.
# Logs exact status, byte sizes, SHA-256 hashes, and failures honestly.

import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Dict, Any

import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "CalmPath-MentalHealthSupport-Academic/1.0"}

GOEMOTIONS_URLS = {
    "goemotions_train.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv",
    "goemotions_dev.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/dev.tsv",
    "goemotions_test.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/test.tsv",
    "goemotions_emotions.txt": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/emotions.txt",
}

# DAIR.AI Emotion dataset hosted on HuggingFace (split parquet/jsonl)
DAIR_URLS = {
    "dair_emotion_train.parquet": "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split/train-00000-of-00001.parquet",
    "dair_emotion_validation.parquet": "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split/validation-00000-of-00001.parquet",
    "dair_emotion_test.parquet": "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split/test-00000-of-00001.parquet",
}

# EmpatheticDialogues archive from Meta/Facebook Research
EMPATHETIC_URLS = {
    "empatheticdialogues.tar.gz": "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 60) -> Dict[str, Any]:
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "status": "cached",
            "url": url,
            "path": str(dest.name),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            total = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
            tmp.replace(dest)
            return {
                "status": "downloaded",
                "url": url,
                "path": str(dest.name),
                "bytes": total,
                "sha256": sha256_file(dest),
            }
    except Exception as exc:
        return {
            "status": "failed",
            "url": url,
            "path": str(dest.name),
            "error": str(exc),
        }


def main() -> int:
    manifest: Dict[str, Any] = {
        "goemotions": {},
        "dair_emotion": {},
        "empathetic_dialogues": {},
    }

    print("=== Downloading GoEmotions (Google Research) ===")
    for name, url in GOEMOTIONS_URLS.items():
        res = download_file(url, RAW_DIR / name)
        manifest["goemotions"][name] = res
        print(f"  [{res['status']}] {name}: {res.get('bytes', res.get('error'))}")

    print("\n=== Downloading DAIR.AI Emotion (HuggingFace) ===")
    for name, url in DAIR_URLS.items():
        res = download_file(url, RAW_DIR / name)
        manifest["dair_emotion"][name] = res
        print(f"  [{res['status']}] {name}: {res.get('bytes', res.get('error'))}")

    print("\n=== Downloading EmpatheticDialogues (Meta Research) ===")
    skip_ed = os.environ.get("SKIP_EMPATHETIC", "0") == "1"
    if skip_ed:
        manifest["empathetic_dialogues"]["status"] = "skipped_by_env"
        print("  [skipped] SKIP_EMPATHETIC=1")
    else:
        for name, url in EMPATHETIC_URLS.items():
            dest = RAW_DIR / name
            res = download_file(url, dest, timeout=120)
            manifest["empathetic_dialogues"][name] = res
            print(f"  [{res['status']}] {name}: {res.get('bytes', res.get('error'))}")
            if res["status"] in ("downloaded", "cached") and dest.exists():
                extract_dir = RAW_DIR / "empatheticdialogues"
                if not extract_dir.exists():
                    try:
                        with tarfile.open(dest, "r:gz") as tar:
                            tar.extractall(path=RAW_DIR, filter="data")
                        print(f"  [extracted] -> {extract_dir}")
                        manifest["empathetic_dialogues"]["extracted"] = True
                    except Exception as exc:
                        print(f"  [extract_failed] {exc}")
                        manifest["empathetic_dialogues"]["extract_error"] = str(exc)

    manifest_path = RAW_DIR / "download_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest to {manifest_path}")

    go_ok = all(v.get("status") in ("downloaded", "cached") for v in manifest["goemotions"].values())
    dair_ok = all(v.get("status") in ("downloaded", "cached") for v in manifest["dair_emotion"].values())
    if not go_ok:
        print("WARNING: GoEmotions download incomplete!", file=sys.stderr)
    if not dair_ok:
        print("WARNING: DAIR.AI Emotion download incomplete!", file=sys.stderr)
    return 0 if (go_ok or dair_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
