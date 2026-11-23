"""Download the public data files into <repo>/data/raw/<source>/ (idempotent, never overwrites).

Usage: uv run python scripts/fetch_data.py [--only mirror1 mirror2 hts hscodecomp] [--data-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import httpx

HF = "https://huggingface.co/datasets/{id}/resolve/main/{file}"
MIRROR1 = "Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs"
SOURCES: dict[str, list[tuple[str, str]]] = {  # name -> [(filename, url)]
    "mirror1": [(f"{s}.jsonl", HF.format(id=MIRROR1, file=f"{s}.jsonl"))
                for s in ("train", "validation", "test")] + [("README.md", HF.format(id=MIRROR1, file="README.md"))],
    "mirror2": [("cross_rulings.json", HF.format(id="orlandowhite/hts-cross-rulings", file="cross_rulings.json")),
                ("cross_rulings_filtered.json",
                 HF.format(id="orlandowhite/hts-cross-rulings", file="cross_rulings_filtered.json"))],  # no card
    "hts": [("hts_current.json",
             "https://hts.usitc.gov/reststop/exportList?from=0101&to=9999&format=JSON&styles=false")],
    "hscodecomp": [("test_data.jsonl", HF.format(id="ATH-MaaS/HSCodeComp", file="data/test_data.jsonl")),
                   ("README.md", HF.format(id="ATH-MaaS/HSCodeComp", file="README.md"))],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> str:
    """Download url to dest unless it already exists with the remote size. Returns 'downloaded' or 'skipped'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        head = client.head(url, headers={"Accept-Encoding": "identity"})
        remote = int(head.headers.get("content-length", -1)) if head.is_success else -1
        if dest.exists():
            if remote == dest.stat().st_size:
                return "skipped"
            if remote != -1:  # present but different size: never overwrite silently
                raise SystemExit(f"{dest} exists with size {dest.stat().st_size} != remote {remote}; delete it to refetch")
            return "skipped"  # remote size unknown (e.g. chunked): keep what we have
        tmp = dest.with_suffix(dest.suffix + ".part")
        with client.stream("GET", url) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
        return "downloaded"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    args = ap.parse_args()
    for name in args.only:
        for filename, url in SOURCES[name]:
            dest = args.data_dir / "raw" / name / filename
            status = fetch(url, dest)
            print(f"{status:10s} {name}/{filename} {dest.stat().st_size:>12,d} B sha256={sha256(dest)}")


if __name__ == "__main__":
    main()
