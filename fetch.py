"""Download and extract the exact CC v1 release (Zenodo 10209837)."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

URL = "https://zenodo.org/api/records/10209837/files/COPD-Cough%20(CC).rar/content"
SIZE = 549_110_942
MD5 = "bad6d34cc5e07699d2878aee61d1ca05"
DATA = Path(__file__).resolve().parent / "data"
NAME = "COPD-Cough (CC)"
TARGET = DATA / "raw" / NAME


def verify(archive):
    if archive.stat().st_size != SIZE:
        raise ValueError(f"Expected {SIZE} bytes for Zenodo v1. Check {archive}.")
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != MD5:
        raise ValueError(f"Zenodo v1 checksum mismatch for {archive}.")
    print("Verified archive size and Zenodo MD5.")


def download():
    archive = DATA / (NAME + ".rar")
    if archive.exists():
        verify(archive)
        return archive
    print("Downloading CC v1 from Zenodo (549 MB)...", flush=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        part = Path(tmp) / "download.rar"
        with urlopen(URL, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        verify(part)
        part.rename(archive)
    return archive


def check_counts(root):
    for label, expected in (("COPD", 221), ("Healthy", 632)):
        count = sum(p.is_file() for p in (root / label).glob("*/*.wav"))
        if count != expected:
            raise ValueError(
                f"Found {count} of {expected} expected {label} WAVs in {root}. "
                "Check the extraction and move any partial folder aside before retrying."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="use an existing v1 RAR instead of downloading"
    )
    parser.add_argument(
        "--extractor", type=Path, help="path to UnRAR or WinRAR executable"
    )
    args = parser.parse_args()
    if args.archive:
        verify(args.archive)
    if TARGET.exists():
        check_counts(TARGET)
        print(f"Already extracted, both class counts match: {TARGET}")
        return

    exe = (
        args.extractor
        or shutil.which("unrar")
        or shutil.which("unrar-nonfree")
        or shutil.which("WinRAR")
    )
    if not exe:
        parser.error("Install UnRAR with RAR5 support or specify --extractor PATH.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    archive = args.archive or download()
    print("Extracting and checking class counts...", flush=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        subprocess.run(
            [str(exe), "x", "-o-", "-y", str(archive.resolve()), tmp + os.sep],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        check_counts(Path(tmp) / NAME)
        (Path(tmp) / NAME).rename(TARGET)
    print(f"Ready: {TARGET}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Fetch failed: {exc}") from exc
