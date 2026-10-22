"""Strict Iris source layout and bounded identity for single/indexed weights."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct

from safetensors import safe_open

from .fitting import InitializationCancelled
from .spec import _unique_object


@dataclass(frozen=True)
class IrisSource:
    entry: Path
    weights: tuple
    metadata: dict
    weight_map: dict

    @property
    def indexed(self):
        return self.entry.name.endswith(".safetensors.index.json")

    @property
    def files(self):
        return tuple(sorted((*self.weights, self.entry))) if self.indexed else self.weights


def file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_index_bytes(path):
    with path.open("rb") as stream:
        raw=stream.read(16*1024*1024+1)
    if len(raw) > 16*1024*1024:
        raise ValueError("Iris source index exceeds size limit")
    return raw


def read_index(path):
    value=json.loads(read_index_bytes(path),object_pairs_hook=_unique_object)
    if not isinstance(value,dict):
        raise ValueError("Iris source index must be an object")
    return value


def inspect_source(path, *, cancelled=None):
    if cancelled is not None and cancelled():
        raise InitializationCancelled("Iris source verification cancelled")
    entry=Path(path).resolve(strict=True)
    if entry.name.endswith(".safetensors.index.json"):
        index=read_index(entry)
        mapping=index.get("weight_map")
        metadata=index.get("metadata")
        if not isinstance(mapping,dict) or not mapping or not isinstance(metadata,dict):
            raise ValueError("Iris source index requires metadata and nonempty weight_map")
        files={}
        for key,name in mapping.items():
            if (not isinstance(key,str) or not isinstance(name,str)
                    or not name.endswith(".safetensors") or Path(name).name!=name
                    or "/" in name or "\\" in name):
                raise ValueError("Invalid Iris source shard mapping")
            shard=(entry.parent/name).resolve(strict=True)
            if shard.parent!=entry.parent:
                raise ValueError("Iris source shards must remain beside their index")
            files[name]=shard
        expected_metadata={key:value for key,value in metadata.items() if key!="total_size"}
        for name,shard in files.items():
            if cancelled is not None and cancelled():
                raise InitializationCancelled("Iris source verification cancelled")
            with safe_open(str(shard),framework="pt",device="cpu") as handle:
                if set(handle.keys())!={key for key,value in mapping.items() if value==name}:
                    raise ValueError("Iris index and shard tensor layout disagree")
                if (handle.metadata() or {})!=expected_metadata:
                    raise ValueError("Iris index and shard metadata disagree")
        return IrisSource(entry,tuple(sorted(files.values())),expected_metadata,dict(mapping))
    if entry.suffix.lower()!=".safetensors":
        raise ValueError("Iris source requires safetensors or an indexed checkpoint")
    with safe_open(str(entry),framework="pt",device="cpu") as handle:
        return IrisSource(entry,(entry,),handle.metadata() or {},{key:entry.name for key in handle.keys()})


def combine_hashes(source, hashes):
    if not source.indexed:
        return hashes[source.entry.name]
    digest=hashlib.sha256()
    for name in sorted(hashes):
        encoded=name.encode("utf-8")
        digest.update(struct.pack("<Q",len(encoded))+encoded+bytes.fromhex(hashes[name]))
    return digest.hexdigest()


def source_identity(source, *, cancelled=None, progress=None):
    hashes={}
    total=sum(path.stat().st_size for path in source.files)
    completed=0
    for path in source.files:
        if cancelled is not None and cancelled():
            raise InitializationCancelled("Iris source verification cancelled")
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            before=os.fstat(stream.fileno())
            while chunk:=stream.read(8*1024*1024):
                if cancelled is not None and cancelled():
                    raise InitializationCancelled("Iris source verification cancelled")
                digest.update(chunk)
                completed+=len(chunk)
                if progress is not None:
                    progress(completed,total)
            if (file_identity(before)!=file_identity(os.fstat(stream.fileno()))
                    or file_identity(before)!=file_identity(path.stat())):
                raise ValueError("Iris source changed during verification")
        hashes[path.name]=digest.hexdigest()
    return combine_hashes(source,hashes),hashes
