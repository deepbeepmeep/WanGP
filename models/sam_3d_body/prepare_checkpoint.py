# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-body, b5c765a.
"""Prepare either released model.ckpt and the PyTorch-only MHR v1.2.2 common and LOD 1 assets.
python -m models.sam_3d_body.prepare_checkpoint <checkpoint folder> <MHR asset folder> <output folder>
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .rig import Rig
from .mapping import native_name

DIGESTS = {"b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf": "dinov3",
           "3b1cb897f4bbd977bf81cbb0b30780a9582681ac642ee112865790ceb4d66056": "vith"}


def rotations():
    # Order of the continuous body and hand rotation features in the two regression heads.
    triples = [(0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
               (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82),
               (88, 72, 76), (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132)]
    order = [i for triple in triples for i in triple]
    order += [i for i in range(130) if i not in order]
    dofs = [size for size in ([3, 1, 1] * 4 + [2, 3, 1, 1]) for _ in range(size)]
    fingers = torch.tensor(sorted(range(27), key=lambda i: dofs[i] != 3))
    return dict(body_order=torch.argsort(torch.tensor(order))[:130], finger_order=fingers.argsort(),
                finger_input=(fingers[:, None] * 2 + torch.arange(2)).flatten())


def pack_rig(source, folder):
    head = {k[10:]: v for k, v in source.items() if k.startswith("head_pose.") and not k.startswith("head_pose.proj.")}
    assert all(torch.equal(source["head_pose_hand." + k], v) for k, v in head.items())
    assert torch.equal(head.pop("hand_pose_comps"), torch.eye(54))
    head["hands"] = torch.cat([head.pop("hand_joint_idxs_left"), head.pop("hand_joint_idxs_right")])
    mapping = head.pop("keypoint_mapping")[:70]
    used = mapping[:, :18439].ne(0).any(0)
    order = torch.cat([used.nonzero().flatten(), (~used).nonzero().flatten()])
    assert used.sum() == 468
    head["keypoint_mapping"] = torch.cat([mapping[:, :18439][:, used], mapping[:, 18439:]], 1)
    head["restore"] = order.argsort()
    with np.load(folder / "rig.npz") as rig, np.load(folder / "lod1.npz") as mesh:
        assert np.array_equal(mesh["faces"], head["faces"]) and rig["fk_sizes"].tolist() == [65, 56, 62, 83]
        for name in ("joint_offsets", "joint_prerotations", "inverse_bind_pose", "fk_indices"):
            head[name] = torch.from_numpy(rig[name])
        head["parameter_transform"] = torch.from_numpy(rig["parameter_transform"][:, :204])
        activation = torch.zeros(3000, 750)
        activation[tuple(rig["0.sparse_indices"])] = torch.from_numpy(rig["0.sparse_weight"])
        head["activation"] = activation
        for name in ("base_shape", "skin_weights", "skin_indices"):
            head[name] = torch.from_numpy(mesh[name])[order]
        assert not head["skin_weights"][:, 4:].count_nonzero()
        head["skin_weights"] = head["skin_weights"][:, :4]
        head["skin_indices"] = head["skin_indices"][:, :4].long()
        head["shape_vectors"] = torch.from_numpy(mesh["shape_vectors"][:45])[:, order]
        blocks = torch.from_numpy(mesh["corrective_blendshapes"]).view(125, 24, 18439, 3).permute(2, 0, 1, 3)
        vertex, group = blocks.ne(0).any((2, 3))[order].nonzero(as_tuple=True)
        assert (vertex < 468).sum() == 2163
        head.update(vertex=vertex, group=group, correctives=blocks[order[vertex], group])
    head.update(rotations())
    Rig().load_state_dict(head, strict=True)
    return {k: v.contiguous() for k, v in head.items()}


def pack_model(source):
    points = []
    for key, tensor in source.items():
        if key.startswith(("head_pose.", "head_pose_hand.")) and ".proj." not in key:
            continue
        if key.startswith(("hand_cls_embed.", "prompt_encoder.not_a_point_embed.")):
            continue
        if key.startswith("prompt_encoder.point_embeddings."):
            points.append((int(key.split(".")[2]), tensor))
            continue
        name = native_name(key)
        if name.startswith("backbone."):
            if name.endswith("bias_mask"):
                continue
            if ".attn.qkv." in name:
                if name.endswith(".bias") and key + "_mask" in source:
                    tensor = tensor * source[key + "_mask"]
                for part, value in zip("qkv", tensor.chunk(3)):
                    yield name.replace("qkv", part + "_proj"), value
                continue
        yield name, tensor
    yield "prompt_encoder.points", torch.cat([v for _, v in sorted(points)])


def write_checked(data, path):
    save_file(data, str(path))
    check = load_file(str(path))
    assert check.keys() == data.keys()
    for key, value in data.items():
        assert check[key].dtype == value.dtype and torch.equal(check[key], value), key
    print(path.name, path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.checkpoint / "model.ckpt"
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
    variant = DIGESTS[digest.hexdigest()]
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    source = state.get("state_dict", state)
    folder = args.output / "sam_3d_body"
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("LICENSE", "LICENSE_MHR"):
        shutil.copyfile(Path(__file__).with_name(name), folder / name)
    write_checked(pack_rig(source, args.assets), folder / "mhr_lod1.safetensors")
    data = {k: v.bfloat16().contiguous() for k, v in pack_model(source)}
    write_checked(data, args.output / f"sam_3d_body_{variant}_bf16.safetensors")


if __name__ == "__main__":
    main()
