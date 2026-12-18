"""Pobranie modelu z Hugging Face.

    python -m tileformer.download                      # Qwen/Qwen3-0.6B -> models/Qwen3-0.6B
    python -m tileformer.download --repo Qwen/Qwen3-1.7B
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt"]


def download(repo: str = "Qwen/Qwen3-0.6B", out: str | None = None) -> Path:
    target = Path(out) if out else Path("models") / repo.split("/")[-1]
    snapshot_download(repo_id=repo, local_dir=target, allow_patterns=PATTERNS)
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    path = download(a.repo, a.out)
    print(f"Model w: {path}")
    for f in sorted(path.iterdir()):
        if f.is_file():
            print(f"  {f.name:32s} {f.stat().st_size / 1e6:10.1f} MB")


if __name__ == "__main__":
    main()
