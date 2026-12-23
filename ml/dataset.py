"""Audit the labeled RDD2022 release and prepare a grouped YOLO dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image


CLASSES = ("D00", "D10", "D20", "D40")
CLASS_IDS = {code: index for index, code in enumerate(CLASSES)}
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CAPTURE_BLOCK_SIZE = 20
NEAR_DISTANCE = 3
COUNTRIES = {
    "china": "China",
    "chinadrone": "China",
    "chinamotorbike": "China",
    "czech": "Czech Republic",
    "czechrepublic": "Czech Republic",
    "india": "India",
    "japan": "Japan",
    "norway": "Norway",
    "unitedstates": "United States",
    "usa": "United States",
}


@dataclass(frozen=True)
class Box:
    class_id: int
    code: str
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Record:
    source: str
    annotation: str
    collection: str
    country: str
    width: int
    height: int
    boxes: tuple[Box, ...]
    sha256: str
    visual_hash: int


class InvalidSample(ValueError):
    pass


def indexed_files(directory: Path, extensions: set[str]) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = defaultdict(list)
    for item in sorted(directory.rglob("*")):
        if item.is_file() and item.suffix.lower() in extensions:
            result[item.stem.casefold()].append(item)
    return result


def difference_hash(image: Image.Image) -> int:
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    fingerprint = 0
    for y in range(8):
        for x in range(8):
            position = y * 9 + x
            fingerprint = (fingerprint << 1) | (pixels[position] > pixels[position + 1])
    return fingerprint


def read_record(
    source: Path, image_path: Path, annotation: Path, collection: str, country: str, other: Counter,
) -> Record:
    try:
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            if image.getexif().get(274, 1) != 1:
                raise InvalidSample("nonstandard_image_orientation")
            fingerprint = difference_hash(image)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidSample("undecodable_image") from error

    try:
        root = ElementTree.parse(annotation).getroot()
    except (OSError, ElementTree.ParseError) as error:
        raise InvalidSample("unreadable_xml") from error

    if root.tag != "annotation":
        raise InvalidSample("invalid_xml_root")
    filename = root.findtext("filename", "").strip()
    if filename and Path(filename.replace("\\", "/")).stem.casefold() != image_path.stem.casefold():
        raise InvalidSample("xml_filename_mismatch")
    try:
        annotated_size = (int(root.findtext("size/width", "")), int(root.findtext("size/height", "")))
    except ValueError as error:
        raise InvalidSample("invalid_xml_dimensions") from error
    if annotated_size != (width, height):
        raise InvalidSample("xml_dimension_mismatch")

    objects = root.findall("object")
    boxes = []
    for obj in objects:
        code = obj.findtext("name", "").strip().upper()
        if not code:
            raise InvalidSample("missing_class_code")
        if code not in CLASS_IDS:
            other[code] += 1
            continue
        try:
            x1, y1, x2, y2 = (
                float(obj.findtext(f"bndbox/{coordinate}", ""))
                for coordinate in ("xmin", "ymin", "xmax", "ymax")
            )
        except ValueError as error:
            raise InvalidSample("invalid_box_coordinates") from error
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            raise InvalidSample("invalid_box_coordinates")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise InvalidSample("out_of_bounds_or_degenerate_box")
        boxes.append(Box(CLASS_IDS[code], code, (x1, y1, x2, y2)))
    if objects and not boxes:
        raise InvalidSample("out_of_scope_only")

    with image_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return Record(
        image_path.relative_to(source).as_posix(), annotation.relative_to(source).as_posix(),
        collection, country, width, height, tuple(boxes), digest, fingerprint,
    )


def scan(source: Path) -> tuple[list[Record], dict]:
    records: list[Record] = []
    issues: list[dict] = []
    other: Counter = Counter()
    collections: Counter = Counter()
    folders = sorted(path for path in source.rglob("train") if (path / "images").is_dir())
    if not folders:
        raise ValueError(f"No RDD2022 train/images directories found under {source}")

    def record_issue(path: Path, reason: str) -> None:
        issues.append({"path": path.relative_to(source).as_posix(), "reason": reason})

    for folder in folders:
        collection = folder.parent.relative_to(source).as_posix()
        country_key = re.sub(r"[^a-z]", "", folder.parent.name.lower())
        country = COUNTRIES.get(country_key, folder.parent.name)
        images = indexed_files(folder / "images", IMAGE_EXTENSIONS)
        labels = indexed_files(folder / "annotations", {".xml"})
        for missing in sorted(labels.keys() - images.keys()):
            for annotation in labels[missing]:
                record_issue(annotation, "missing_image")
        for stem, image_paths in images.items():
            annotations = labels.get(stem, [])
            if len(image_paths) > 1 or len(annotations) > 1:
                for path in image_paths:
                    record_issue(path, "ambiguous_pair")
                continue
            image_path = image_paths[0]
            if not annotations:
                record_issue(image_path, "missing_annotation")
                continue
            try:
                record = read_record(source, image_path, annotations[0], collection, country, other)
            except InvalidSample as error:
                record_issue(image_path, str(error))
            else:
                records.append(record)
                collections[collection] += 1
    return records, {
        "collections": collections,
        "ignored_class_counts": other,
        "exclusion_counts": Counter(issue["reason"] for issue in issues),
        "exclusions": issues,
    }


class Groups:
    def __init__(self, size: int):
        self.parents = list(range(size))

    def root(self, index: int) -> int:
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left: int, right: int) -> None:
        left, right = self.root(left), self.root(right)
        if left != right:
            self.parents[max(left, right)] = min(left, right)


def group_records(records: list[Record]) -> dict[int, list[int]]:
    groups = Groups(len(records))
    hashes: dict[str, int] = {}
    blocks: dict[tuple[str, str, int], int] = {}
    visual: dict[int, int] = {}
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

    for index, record in enumerate(records):
        groups.join(index, hashes.setdefault(record.sha256, index))
        match = re.fullmatch(r"(.*?)(\d+)", Path(record.source).stem.casefold())
        if match:
            prefix, suffix = match.groups()
            block = (record.collection, prefix, int(suffix) // CAPTURE_BLOCK_SIZE)
            groups.join(index, blocks.setdefault(block, index))

        fingerprint = record.visual_hash
        if fingerprint in visual:
            groups.join(index, visual[fingerprint])
            continue
        # At Hamming distance <= 3, at least one of four 16-bit chunks agrees.
        keys = [(chunk, (fingerprint >> (16 * chunk)) & 0xFFFF) for chunk in range(4)]
        candidates = {other for key in keys for other in buckets[key]}
        for candidate in candidates:
            if (fingerprint ^ records[candidate].visual_hash).bit_count() <= NEAR_DISTANCE:
                groups.join(index, candidate)
        visual[fingerprint] = index
        for key in keys:
            buckets[key].append(index)

    result: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        result[groups.root(index)].append(index)
    return result


def group_features(members: list[int], records: list[Record]) -> Counter:
    features: Counter = Counter({"images": len(members)})
    for index in members:
        record = records[index]
        features[f"country:{record.country}"] += 1
        for code in {box.code for box in record.boxes}:
            features[f"class:{code}"] += 1
    return features


def assign_splits(groups: dict[int, list[int]], records: list[Record], seed: int) -> dict[int, str]:
    profiles = {group: group_features(members, records) for group, members in groups.items()}
    totals: Counter = Counter()
    for profile in profiles.values():
        totals.update(profile)
    targets = {
        split: {key: total * ratio for key, total in totals.items()}
        for split, ratio in SPLITS.items()
    }
    counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
    assignments: dict[int, str] = {}

    def placement_cost(split: str, profile: Counter, direction: int = 1) -> float:
        result = 0.0
        for key, size in profile.items():
            target = targets[split][key]
            delta = direction * size
            error = counts[split][key] - target
            result += (2 * error * delta + delta**2) / max(1, target)
        return result

    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda group: len(groups[group]), reverse=True)
    for group in ordered:
        profile = profiles[group]
        split = min(SPLITS, key=lambda name: placement_cost(name, profile))
        assignments[group] = split
        counts[split].update(profile)

    required = ("images", *(f"class:{code}" for code in CLASSES))
    for split in SPLITS:
        for feature in required:
            if counts[split][feature]:
                continue
            candidates = []
            for group, origin in assignments.items():
                profile = profiles[group]
                if not profile[feature] or origin == split:
                    continue
                if any(profile[key] and counts[origin][key] == profile[key] for key in required):
                    continue
                cost = placement_cost(origin, profile, -1) + placement_cost(split, profile)
                candidates.append((cost, group, origin))
            if candidates:
                _, group, origin = min(candidates)
                counts[origin].subtract(profiles[group])
                counts[split].update(profiles[group])
                assignments[group] = split
    return assignments


def yolo_label(record: Record) -> str:
    lines = []
    for box in record.boxes:
        x1, y1, x2, y2 = box.xyxy
        normalized = (
            (x1 + x2) / (2 * record.width), (y1 + y2) / (2 * record.height),
            (x2 - x1) / record.width, (y2 - y1) / record.height,
        )
        lines.append(f"{box.class_id} " + " ".join(f"{value:.10g}" for value in normalized) + "\n")
    return "".join(lines)


def write_json(path: Path, contents: dict) -> None:
    path.write_text(json.dumps(contents, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare(source: Path, output: Path, seed: int = 42) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output must be separate directories")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output already contains data: {output}. Choose a new output directory.")

    records, audit = scan(source)
    groups = group_records(records)
    assignments = assign_splits(groups, records, seed)
    stats = {
        split: {
            "images": 0, "verified_negatives": 0, "groups": 0,
            "class_boxes": Counter(dict.fromkeys(CLASSES, 0)), "countries": Counter(),
        }
        for split in SPLITS
    }
    images = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rdd2022-", dir=output.parent) as temporary:
        staged = Path(temporary) / "prepared"
        for split in SPLITS:
            (staged / "images" / split).mkdir(parents=True)
            (staged / "labels" / split).mkdir(parents=True)

        for group, members in groups.items():
            split = assignments[group]
            stats[split]["groups"] += 1
            for index in members:
                record = records[index]
                original = Path(record.source)
                stem = f"{index:06d}_{original.stem}"
                image_path = Path("images", split, stem + original.suffix.lower())
                label_path = Path("labels", split, stem + ".txt")
                link_or_copy(source / original, staged / image_path)
                (staged / label_path).write_text(yolo_label(record), encoding="utf-8")
                images.append({
                    **asdict(record),
                    "image": image_path.as_posix(), "label": label_path.as_posix(),
                    "split": split, "group": records[group].source,
                })
                stats[split]["images"] += 1
                stats[split]["verified_negatives"] += not record.boxes
                stats[split]["class_boxes"].update(box.code for box in record.boxes)
                stats[split]["countries"][record.country] += 1

        missing = {
            split: [code for code in CLASSES if not stats[split]["class_boxes"][code]]
            for split in SPLITS
        }
        exact_sizes = Counter(record.sha256 for record in records)
        audit.update(
            seed=seed, target_ratios=SPLITS, splits=stats, missing_classes=missing,
            grouping={
                "exact_duplicate_sets": sum(count > 1 for count in exact_sizes.values()),
                "largest_group": max(map(len, groups.values()), default=0),
                "image_id_block_size": CAPTURE_BLOCK_SIZE,
                "difference_hash_hamming_distance": NEAR_DISTANCE,
            },
        )
        write_json(staged / "audit.json", audit)
        write_json(staged / "manifest.json", {"seed": seed, "classes": CLASSES, "images": images})
        # With no path override, Ultralytics resolves these beside the YAML.
        yaml = [f"{split}: images/{split}" for split in SPLITS]
        yaml.append("names:")
        yaml.extend(f"  {index}: {code}" for index, code in enumerate(CLASSES))
        (staged / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        staged.rename(output)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Permit missing class coverage for a dataset sample. Full training needs all classes.",
    )
    args = parser.parse_args()
    try:
        audit = prepare(args.source, args.output, args.seed)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "exclusions"}, indent=2))
    if any(audit["missing_classes"].values()) and not args.allow_incomplete:
        parser.exit(1, f"Missing split class coverage. See {args.output / 'audit.json'} for details.\n")


if __name__ == "__main__":
    main()
