#!/usr/bin/env bash
set -euo pipefail

data_root=${1:-data}
archive_name=RDD2022_released_through_CRDDC2022.zip
archive_url=https://ndownloader.figshare.com/files/38030910
archive_md5=b62bd51d2ffcfaa76c60f234f0cc2bb3

mkdir -p "$data_root/downloads" "$data_root/raw"
cd "$data_root"
archive="downloads/$archive_name"

if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 4 --retry-delay 2 --continue-at - \
        --output "$archive.part" "$archive_url"
    printf '%s  %s\n' "$archive_md5" "$archive.part" | md5sum --check
    mv "$archive.part" "$archive"
else
    printf '%s  %s\n' "$archive_md5" "$archive" | md5sum --check
fi

sha256sum "$archive" > downloads/rdd2022.sha256
python - "$archive" <<'PY'
import sys
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile

root = Path("raw").resolve()
def extract_training(archive: ZipFile) -> int:
    count = 0
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if member.is_dir() or "train" not in path.parts or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".xml"}:
            continue
        target = root.joinpath(*path.parts).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Unsafe archive member: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open("wb") as destination:
            copyfileobj(source, destination)
        count += 1
    return count


with ZipFile(sys.argv[1]) as archive:
    count = extract_training(archive)
    for country in archive.infolist():
        if country.is_dir() or PurePosixPath(country.filename).suffix.lower() != ".zip":
            continue
        print(f"Extracting {country.filename}", flush=True)
        with TemporaryFile(dir="downloads") as staged, archive.open(country) as packed:
            copyfileobj(packed, staged, length=1024 * 1024)
            staged.seek(0)
            with ZipFile(staged) as country_archive:
                count += extract_training(country_archive)
if count == 0:
    raise SystemExit("No labeled training files were found.")
print(f"Extracted {count} training images and XML files to {root}")
PY
