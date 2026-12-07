#!/usr/bin/env python3
"""Download and extract the six human tonsil inputs from the cited release."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

URL = "https://zenodo.org/records/12654113/files/data_imputation.zip?download=1"
MD5 = "9435a1d1c5b38953aa600118acceb3de"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data/datasets/Human_tonsil"
MEMBERS = {
    ("Human_tonsil", f"slice{i}", f"s{i}_adata_{modality}.h5ad")
    for i in range(1, 4)
    for modality in ("rna", "adt")
}


def extract(archive_path, output):
    if output.exists():
        raise FileExistsError(f"Dataset directory already exists: {output}")
    with archive_path.open("rb") as source:
        checksum = hashlib.file_digest(source, "md5").hexdigest()
    if checksum != MD5:
        raise ValueError(f"Source archive MD5 mismatch: {checksum}; expected {MD5}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        members = {}
        for item in archive.infolist():
            key = PurePosixPath(item.filename).parts[-3:]
            if not item.is_dir() and key in MEMBERS:
                if key in members:
                    raise ValueError(f"Duplicate archive member for {'/'.join(key)}")
                members[key] = item
        if set(members) != MEMBERS:
            missing = sorted("/".join(key) for key in MEMBERS - set(members))
            raise ValueError(f"Missing tonsil input files: {missing}")
        with tempfile.TemporaryDirectory(prefix="tonsil_extract_", dir=output.parent) as temporary:
            staged = Path(temporary) / output.name
            for key, item in sorted(members.items()):
                destination = staged.joinpath(*key[1:])
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
            os.rename(staged, output)
    print(f"Extracted six checksum-verified input files to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing data_imputation.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.archive:
        extract(args.archive, args.output)
        return

    if args.output.exists():
        parser.error(f"Dataset directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tonsil_download_", dir=args.output.parent) as temporary:
        downloaded = Path(temporary) / "data_imputation.zip"
        request = urllib.request.Request(URL, headers={"User-Agent": "HyperSMA human tonsil dataset"})
        with urllib.request.urlopen(request, timeout=60) as response, downloaded.open("xb") as target:
            shutil.copyfileobj(response, target, 1024 * 1024)
        extract(downloaded, args.output)


if __name__ == "__main__":
    main()
