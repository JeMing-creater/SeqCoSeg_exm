"""Lossless aligned MRI cache reader."""
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

FORMAT = "hsl-lossless-zslabs-v1"



class SlabCase:
    """Read only requested Z slabs; checksums are checked on every chunk read."""

    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text())
        m = self.metadata
        if m.get("format") != FORMAT:
            raise ValueError("unsupported slab cache format")
        shape = m["shape"]
        if len(shape) != 4 or any(type(v) is not int or v < 1 for v in shape):
            raise ValueError("invalid tensor shape")
        for kind, dtype in [("image", np.float16), ("label", np.uint8)]:
            if np.dtype(m["dtypes"][kind]) != np.dtype(dtype):
                raise ValueError("invalid tensor dtype")
            position = 0
            for chunk in m["chunks"][kind]:
                if (chunk["start"] != position or not position < chunk["stop"] <= shape[-1]
                        or Path(chunk["file"]).name != chunk["file"]):
                    raise ValueError("invalid slab index")
                position = chunk["stop"]
            if position != shape[-1]:
                raise ValueError("incomplete slab index")

    def read(self, kind, z_start=0, z_stop=None):
        if kind not in ("image", "label"):
            raise ValueError("kind must be image or label")
        shape = self.metadata["shape"]
        if z_stop is None:
            z_stop = shape[-1]
        if (type(z_start) is not int or type(z_stop) is not int
                or not 0 <= z_start < z_stop <= shape[-1]):
            raise ValueError("invalid half-open Z range")
        dtype = np.dtype(self.metadata["dtypes"][kind])
        pieces = []
        for chunk in self.metadata["chunks"][kind]:
            begin, end = chunk["start"], chunk["stop"]
            if end <= z_start or begin >= z_stop:
                continue
            encoded = (self.path / chunk["file"]).read_bytes()
            if (len(encoded) != chunk["encoded_bytes"]
                    or hashlib.sha256(encoded).hexdigest() != chunk["sha256"]):
                raise ValueError("slab checksum mismatch")
            chunk_shape = (*shape[:-1], end - begin)
            expected = int(np.prod(chunk_shape)) * dtype.itemsize
            if expected != chunk["raw_bytes"]:
                raise ValueError("invalid decoded byte length metadata")
            decoder = zlib.decompressobj()
            raw = decoder.decompress(encoded, expected + 1)
            if len(raw) != expected or not decoder.eof or decoder.unused_data:
                raise ValueError("decoded slab length mismatch")
            array = np.frombuffer(raw, dtype=dtype).reshape(chunk_shape)
            pieces.append(array[..., max(z_start - begin, 0):min(z_stop, end) - begin])
        return np.concatenate(pieces, axis=-1)
