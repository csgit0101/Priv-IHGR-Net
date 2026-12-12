from collections import defaultdict
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import tarfile

import numpy as np
from PIL import Image


FRAME_SHAPE = (64, 44)
SLOTS = 30
IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg"}


def natural_key(value):
    return tuple(int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(value)))


def sample_indices(length):
    count = min(SLOTS, length)
    if count == 0:
        raise ValueError("A sequence needs at least one frame.")
    return np.linspace(0, length - 1, count, dtype=int)


def normalize_frame(image):
    array = np.asarray(image.convert("L"))
    mask = array >= 128 if array.max() > 1 else array > 0
    if mask.shape == FRAME_SHAPE:
        return mask
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return np.zeros(FRAME_SHAPE, dtype=bool)
    crop = mask[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    width = max(1, round(crop.shape[1] * FRAME_SHAPE[0] / crop.shape[0]))
    image = Image.fromarray(crop.astype(np.uint8) * 255)
    scaled = np.asarray(image.resize((width, FRAME_SHAPE[0]), Image.Resampling.NEAREST)) > 0
    mass = np.cumsum(scaled.sum(axis=0))
    center = int(np.searchsorted(mass, mass[-1] / 2)) if mass[-1] else width // 2
    left = center - FRAME_SHAPE[1] // 2
    source_start, source_end = max(0, left), min(width, left + FRAME_SHAPE[1])
    result = np.zeros(FRAME_SHAPE, dtype=bool)
    result[:, source_start - left:source_end - left] = scaled[:, source_start:source_end]
    return result


def window_from_frames(frames):
    result = np.zeros((SLOTS, *FRAME_SHAPE), dtype=np.uint8)
    valid = np.zeros(SLOTS, dtype=bool)
    for index, frame in enumerate(frames):
        result[index] = normalize_frame(frame)
        valid[index] = True
    if not valid.any():
        raise ValueError("A sequence needs at least one frame.")
    return result, valid


def directory_window(directory):
    frames = sorted(
        (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: natural_key(path.name),
    )

    def selected():
        for idx in sample_indices(len(frames)):
            with Image.open(frames[idx]) as frame:
                yield frame

    return window_from_frames(selected())


def load_window(path):
    if path.is_dir():
        return directory_window(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as cached:
            data = cached["silhouettes"]
            valid = cached["valid"].astype(bool)
        if data.shape != (SLOTS, *FRAME_SHAPE) or valid.shape != (SLOTS,) or not valid.any():
            raise ValueError(f"Invalid aligned sequence: {path}")
        return ((data > 0) & valid[:, None, None]).astype(np.uint8), valid
    if path.suffix == ".npy":
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 3:
            raise ValueError(f"Expected [frames, height, width] in {path}")
        return window_from_frames(
            Image.fromarray((raw[idx] > 0).astype(np.uint8) * 255)
            for idx in sample_indices(len(raw))
        )
    raise ValueError(f"Expected a frame directory, .npy, or .npz: {path}")


def casia_archive_windows(path, recordings):
    """Read official per-subject archives without extracting archive paths."""
    grouped = defaultdict(list)
    with tarfile.open(path, "r:*") as archive:
        for member in archive:
            file = PurePosixPath(member.name)
            if not member.isfile() or file.suffix.lower() not in IMAGE_SUFFIXES or len(file.parts) < 4:
                continue
            subject, sequence, view = file.parts[-4:-1]
            if (subject, sequence, view) in recordings:
                grouped[(subject, sequence, view)].append(member)
        for identifiers, members in sorted(grouped.items()):
            members.sort(key=lambda entry: natural_key(PurePosixPath(entry.name).name))

            def selected():
                for idx in sample_indices(len(members)):
                    with archive.extractfile(members[idx]) as source:
                        with Image.open(BytesIO(source.read())) as frame:
                            yield frame

            yield identifiers, window_from_frames(selected())
