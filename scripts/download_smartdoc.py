from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm


DATASETS = {
    "sample": {
        "url": "https://zenodo.org/records/1230218/files/sampleDataset.tar.gz?download=1",
        "filename": "sampleDataset.tar.gz",
        "description": "SmartDoc sample dataset, about 21 MB.",
    },
    "full": {
        "url": "https://github.com/jchazalon/smartdoc15-ch1-dataset/releases/download/v2.0.0/frames.tar.gz",
        "filename": "frames.tar.gz",
        "description": "SmartDoc 2015 challenge 1 extracted frames, about 972 MiB.",
    },
}


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "document-scanner"})
    with urllib.request.urlopen(request) as response:
        total = int(response.headers.get("Content-Length", 0))
        with destination.open("wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                bar.update(len(chunk))


def safe_extract(archive: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = output_dir.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"Unsafe link in archive: {member.name}")
            if not (member.isdir() or member.isfile()):
                raise RuntimeError(f"Unsupported archive member type: {member.name}")
            target = (output_dir / member.name).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                raise RuntimeError(f"Unsafe path in archive: {member.name}")
            tar.extract(member, output_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download SmartDoc dataset files.")
    parser.add_argument("--variant", choices=DATASETS.keys(), default="sample", help="Dataset variant to download.")
    parser.add_argument("--output-dir", default="data/raw", help="Directory for archives.")
    parser.add_argument("--extract", action="store_true", help="Extract archive after download.")
    parser.add_argument("--force", action="store_true", help="Redownload even if archive exists.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    info = DATASETS[args.variant]
    archive = Path(args.output_dir) / info["filename"]
    if archive.exists() and not args.force:
        print(f"Using existing archive: {archive}")
    else:
        print(info["description"])
        download(info["url"], archive)

    if args.extract:
        extract_dir = Path(args.output_dir) / args.variant
        safe_extract(archive, extract_dir)
        print(f"Extracted to: {extract_dir}")
    else:
        print(f"Archive ready: {archive}")


if __name__ == "__main__":
    main()
