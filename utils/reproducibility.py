import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    extends = data.pop("extends", None)
    if extends:
        with (path.parent / extends).open(encoding="utf-8") as stream:
            parent = yaml.safe_load(stream)
        if parent.get("extends"):
            data = {**load_config(path.parent / extends), **data}
        else:
            data = {**parent, **data}
    return data


def select_cuda(device):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Priv-IHGR-Net requires a CUDA device, for example cuda:0.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use a Linux host with an NVIDIA driver and a CUDA build of PyTorch.")
    if device.index is not None:
        torch.cuda.set_device(device)
    return torch.device("cuda", torch.cuda.current_device())


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def json_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or data.get("format") != 1:
        raise ValueError(f"Unrecognized Priv-IHGR-Net checkpoint: {path}")
    config = data.get("config")
    if not isinstance(config, dict) or config.get("dataset") not in ("casia-b", "ou-mvlp"):
        raise ValueError("The checkpoint must record a CASIA-B or OU-MVLP training run.")
    return data
