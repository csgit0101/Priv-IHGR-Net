import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import Dataset

from . import casia_b, ou_mvlp
from .preprocessing import load_window


DATASETS = {"casia-b": casia_b, "ou-mvlp": ou_mvlp}
SPLITS = {"fit", "holdout", "val", "test"}


@dataclass
class Sequence:
    sequence_id: str
    subject: str
    sequence: str
    view: str
    split: str
    path: Path

    @property
    def condition(self):
        return self.sequence[:2] if "-" in self.sequence else "all"

    @property
    def recognition_role(self):
        protocol = casia_b if "-" in self.sequence else ou_mvlp
        return protocol.recognition_role(self.sequence)


def recording_parts(dataset, subject, sequence, view):
    if dataset not in DATASETS:
        raise ValueError("The dataset must be CASIA-B or OU-MVLP.")
    protocol = DATASETS[dataset]
    return protocol.recording(int(subject), sequence.strip().lower(), int(view))


def read_partitions(path, dataset):
    partitions = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"sequence_id", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("The partition CSV requires sequence_id and split columns.")
        for row in reader:
            fields = row["sequence_id"].strip().split("/")
            if len(fields) != 3:
                raise ValueError("Partition identifiers must use subject/acquisition/view.")
            parts = recording_parts(dataset, *fields)
            identifier = "/".join(parts)
            split = row["split"].strip().lower()
            if identifier in partitions or split not in SPLITS:
                raise ValueError(f"Duplicate recording or invalid split for {identifier}.")
            partitions[identifier] = split
    if not partitions:
        raise ValueError("The partition CSV is empty.")
    return partitions


def validate_records(rows):
    if not rows:
        raise ValueError("The manifest contains no recordings.")
    ids, captures, paths, subject_roles = set(), set(), set(), {}
    for row in rows:
        capture = (row.subject, row.sequence, row.view)
        if not row.sequence_id or row.split not in SPLITS:
            raise ValueError(f"Invalid identifier or split for {row.sequence_id}.")
        if row.sequence_id in ids or capture in captures or row.path in paths:
            raise ValueError(f"Duplicate observation: {row.sequence_id}")
        ids.add(row.sequence_id)
        captures.add(capture)
        paths.add(row.path)
        population = "fit" if row.split == "holdout" else row.split
        if subject_roles.setdefault(row.subject, population) != population:
            raise ValueError(f"Subject {row.subject} occurs in more than one identity partition.")


def read_manifest(path, dataset):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sequence_id", "subject", "sequence", "view", "split", "path"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns {', '.join(sorted(required))}.")
        rows = []
        for row in reader:
            subject, sequence, view = recording_parts(dataset, row["subject"], row["sequence"], row["view"])
            if not row["path"].strip():
                raise ValueError(f"Missing silhouette path for {row['sequence_id']}.")
            rows.append(Sequence(
                row["sequence_id"].strip(), subject, sequence, view, row["split"].strip().lower(),
                (path.parent / row["path"]).resolve(),
            ))
    validate_records(rows)
    return rows


def write_manifest(path, rows):
    validate_records(rows)
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sequence_id", "subject", "sequence", "view", "split", "path"))
            for row in rows:
                writer.writerow((
                    row.sequence_id, row.subject, row.sequence, row.view, row.split,
                    os.path.relpath(row.path, path.parent),
                ))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def manifest_digest(rows):
    records = [(row.sequence_id, row.subject, row.sequence, row.view, row.split) for row in rows]
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def class_mapping(rows):
    return {subject: i for i, subject in enumerate(sorted({row.subject for row in rows if row.split == "fit"}))}


class SilhouetteDataset(Dataset):
    def __init__(self, rows, labels=None):
        self.rows = list(rows)
        self.labels = {} if labels is None else labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        silhouettes, valid = load_window(row.path)
        return {
            "silhouettes": torch.from_numpy(silhouettes),
            "valid": torch.from_numpy(valid),
            "target": self.labels.get(row.subject, -1),
            "sequence_id": row.sequence_id,
        }
