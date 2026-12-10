"""Obfuscation for the hidden test blobs (keeps them unreadable to a method that
greps the filesystem while it runs; decoded only in the evaluator's memory)."""
from __future__ import annotations

import hashlib
import json
import zlib

_KEY = hashlib.sha256(b"ultragym-hidden-test-v1").digest()


def _keystream(n: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(_KEY + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:n])


def encode(obj) -> bytes:
    raw = zlib.compress(json.dumps(obj, ensure_ascii=True).encode(), 9)
    return bytes(a ^ b for a, b in zip(raw, _keystream(len(raw))))


def decode(blob: bytes):
    raw = bytes(a ^ b for a, b in zip(blob, _keystream(len(blob))))
    return json.loads(zlib.decompress(raw).decode())
