"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": use full id so skewed depots spread evenly
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # crc32 is deterministic across spawned processes, unlike salted built-in hash()
    return zlib.crc32(key.encode("utf-8")) % n
