from dataclasses import dataclass, field
import hashlib
import hmac

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DomainKey:
    label: str
    secret: bytes = field(repr=False)

    def __post_init__(self):
        if not self.label or len(self.secret) != 16:
            raise ValueError("A domain needs a label and a 128-bit key.")

    @classmethod
    def from_hex(cls, label, value):
        if not isinstance(value, str) or len(value.strip()) != 32:
            raise ValueError("A domain seed must contain 32 hexadecimal digits.")
        try:
            key = bytes.fromhex(value.strip())
        except ValueError:
            raise ValueError("A domain seed must contain 32 hexadecimal digits.") from None
        return cls(label, key)

    @property
    def fingerprint(self):
        return hashlib.sha256(self.secret).hexdigest()[:24]

    def generator(self, device, purpose, sequence_id=""):
        message = f"{purpose}\0{sequence_id}".encode()
        digest = hmac.digest(self.secret, message, "sha256")
        return torch.Generator(device=device).manual_seed(int.from_bytes(digest[:8], "big"))


def orthogonal_blocks(key, dim, count, device, dtype=torch.float32, purpose="krtp"):
    width, remainder = divmod(dim, count)
    if remainder or width < 1:
        raise ValueError("Template dimension must be a positive multiple of the block count.")
    rng = key.generator(device, purpose)
    gaussian = torch.randn(count, width, width, device=device, generator=rng)
    q, r = torch.linalg.qr(gaussian)
    signs = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1, 1)
    return (q * signs[..., None, :]).to(dtype)


def uniform_quantize(clipped, bits):
    if bits == 1:
        codes = (clipped >= 0).to(torch.uint8)
        return codes, codes.to(clipped.dtype) * 2 - 1
    if not 2 <= bits <= 8:
        raise ValueError("Quantized templates use 1 to 8 bits per coordinate.")
    half_levels = (2**bits - 1) / 2
    codes = torch.round((clipped + 1) * half_levels).to(torch.uint8)
    return codes, codes.to(clipped.dtype) / half_levels - 1


def pack_codes(codes, bits):
    """Little-endian bit packing, with zero padding in the final byte."""
    if bits == 0:
        raise ValueError("Continuous representations cannot be bit-packed.")
    if not 1 <= bits <= 8 or codes.dtype != torch.uint8:
        raise ValueError("Expected uint8 quantization indices with a width of 1 to 8 bits.")
    shifts = torch.arange(bits, device=codes.device)
    plane = ((codes[..., None] >> shifts) & 1).flatten(-2)
    plane = F.pad(plane, (0, -plane.shape[-1] % 8))
    byte_shifts = torch.arange(8, device=codes.device)
    return (plane.unflatten(-1, (-1, 8)) << byte_shifts).sum(-1).to(torch.uint8)


class KRTPHead(nn.Module):
    def __init__(self, in_dim=256, dim=256, blocks=8, bits=4):
        super().__init__()
        if dim < 1 or blocks < 1 or dim % blocks or not 0 <= bits <= 8:
            raise ValueError("Invalid template dimension, block count, or bit width.")
        self.proj = nn.Linear(in_dim, dim)
        self.coord_norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.blocks = blocks
        self.bits = bits

    def forward(self, embedding, rotation, use_ste):
        standardized = 0.42 * self.coord_norm(self.proj(embedding))
        chunks = standardized.unflatten(-1, (self.blocks, -1))
        rotated = torch.einsum("kij,bkj->bki", rotation, chunks).flatten(1)
        if self.bits == 0:
            return rotated, None, {}
        clipped = rotated.clamp(-1, 1)
        codes, discrete = uniform_quantize(clipped, self.bits)
        # Forward is exactly the discrete representation, even in floating point.
        value = discrete + (clipped - clipped.detach()) if use_ste else discrete
        info = {
            "clip_rate": (rotated.abs() > 1).float().mean(dim=1),
            "clipped_mse": (discrete - clipped).square().mean(dim=1),
            "projection_mse": (discrete - rotated).square().mean(dim=1),
        }
        return value, codes, info
