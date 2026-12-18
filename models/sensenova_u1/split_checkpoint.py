# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Splits a native SenseNova U1 checkpoint into its two MMGP models, tensors, names and metadata unchanged: the text encoder (understanding
layers, token table, output head, image embedder) and the transformer (generation layers and modules).
    python -m models.sensenova_u1.split_checkpoint <checkpoint> <transformer output> <text encoder output>
Each tensor is read back from the new files and compared with the source."""
import json
import os
import struct
import sys

BLOCK = 1 << 26


def is_transformer_key(name):
    return "_mot_gen" in name or name.startswith("fm_modules.")


def read_header(path):
    with open(path, "rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        return json.loads(file.read(size)), 8 + size


def _chunks(file, start, size):
    file.seek(start)
    while size:
        block = file.read(min(size, BLOCK))
        if not block:
            raise EOFError("Truncated checkpoint")
        yield block
        size -= len(block)


def _write(source, source_base, entries, metadata, output):
    header, offset = {"__metadata__": metadata} if metadata else {}, 0
    for name, entry in entries:
        start, end = entry["data_offsets"]
        header[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, offset + end - start]}
        offset += end - start
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "xb") as file:
        file.write(struct.pack("<Q", len(data)) + data)
        for _, entry in entries:
            start, end = entry["data_offsets"]
            for block in _chunks(source, source_base + start, end - start):
                file.write(block)
    return offset


def verify(source_path, outputs):
    header, base = read_header(source_path)
    header.pop("__metadata__", None)
    with open(source_path, "rb") as source:
        for output in outputs:
            split, split_base = read_header(output)
            split.pop("__metadata__", None)
            with open(output, "rb") as file:
                for name, entry in split.items():
                    origin = header.pop(name)
                    start, end = entry["data_offsets"]
                    if (entry["dtype"], entry["shape"]) != (origin["dtype"], origin["shape"]):
                        raise ValueError(f"{name}: dtype or shape changed")
                    pairs = zip(_chunks(file, split_base + start, end - start), _chunks(source, base + origin["data_offsets"][0], end - start))
                    if not all(a == b for a, b in pairs):
                        raise ValueError(f"{name}: data changed")
    if header:
        raise ValueError(f"Tensors left out: {sorted(header)[:5]}")


def main(source_path, transformer_path, text_encoder_path):
    header, base = read_header(source_path)
    metadata = header.pop("__metadata__", None)
    entries = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
    with open(source_path, "rb") as source:
        for output, transformer in ((transformer_path, True), (text_encoder_path, False)):
            size = _write(source, base, [entry for entry in entries if is_transformer_key(entry[0]) == transformer], metadata, output)
            print(f"{output}: {size / (1 << 30):.2f} GiB")
    verify(source_path, (transformer_path, text_encoder_path))
    print("Verified: every tensor is identical")


if __name__ == "__main__":
    main(*sys.argv[1:4])
