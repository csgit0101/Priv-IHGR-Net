import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from datasets.manifest import Sequence, read_partitions, write_manifest
from datasets.preprocessing import IMAGE_SUFFIXES, casia_archive_windows


def nested_sequences(root):
    for subject in sorted(root.iterdir()):
        if not subject.is_dir() or not subject.name.isdigit():
            continue
        for sequence in sorted(subject.iterdir()):
            if not sequence.is_dir():
                continue
            for view in sorted(sequence.iterdir()):
                if view.name.isdigit() and view.is_dir():
                    cached = sorted(p for p in view.iterdir() if p.suffix in (".npz", ".npy"))
                    if cached or any(p.suffix.lower() in IMAGE_SUFFIXES for p in view.iterdir()):
                        yield (subject.name, sequence.name, view.name), cached[0] if cached else view


def ou_flat_sequences(root):
    for view_sequence in sorted(root.glob("Silhouette_*-*")):
        view, sequence = view_sequence.name.split("_", 1)[1].split("-", 1)
        if not view_sequence.is_dir() or not view.isdigit() or sequence not in ("00", "01"):
            continue
        for subject in sorted(view_sequence.iterdir()):
            if subject.is_dir() and subject.name.isdigit():
                if any(path.suffix.lower() in IMAGE_SUFFIXES for path in subject.iterdir()):
                    yield (subject.name, sequence, view), subject


def recording_id(recording, dataset):
    person, sequence, view = recording
    subject = str(int(person)).zfill(3 if dataset == "casia-b" else 5)
    view = f"{int(view):03d}"
    return f"{subject}/{sequence.lower()}/{view}"


def locate_recordings(root, output, dataset, partitions):
    paths = {}
    for recording, path in nested_sequences(root):
        identifier = recording_id(recording, dataset)
        if identifier in partitions:
            paths[identifier] = path
    if dataset == "ou-mvlp":
        for recording, path in ou_flat_sequences(root):
            identifier = recording_id(recording, dataset)
            if identifier in partitions:
                paths.setdefault(identifier, path)
        return paths

    remaining = {}
    for identifier in partitions.keys() - paths.keys():
        subject, sequence, view = identifier.split("/")
        remaining.setdefault(subject, set()).add((subject, sequence, view))
    for subject, recordings in sorted(remaining.items()):
        archive = root / f"{subject}.tar.gz"
        if not archive.is_file():
            continue
        print(f"CASIA-B {subject}", flush=True)
        for recording, (frames, valid) in casia_archive_windows(archive, recordings):
            person, sequence, view = recording
            target = output / "sequences" / person / sequence / f"{view}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, silhouettes=frames, valid=valid)
            temporary.replace(target)
            paths["/".join(recording)] = target
    return paths


def main():
    parser = argparse.ArgumentParser(description="Index dataset silhouettes using a recorded experimental partition.")
    parser.add_argument("--dataset", choices=("casia-b", "ou-mvlp"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    args = parser.parse_args()

    root, output = args.root.resolve(), args.output.resolve()
    if not root.is_dir():
        parser.error(f"Silhouette directory does not exist: {root}")
    partitions = read_partitions(args.partitions, args.dataset)
    paths = locate_recordings(root, output, args.dataset, partitions)
    missing = partitions.keys() - paths.keys()
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        parser.error(f"{len(missing)} protocol recordings are missing from {root}: {examples}")
    rows = [
        Sequence(identifier, *identifier.split("/"), split, paths[identifier])
        for identifier, split in partitions.items()
    ]
    path = output / "manifest.csv"
    write_manifest(path, rows)
    print(path)
    print(dict(Counter(row.split for row in rows)))


if __name__ == "__main__":
    main()
