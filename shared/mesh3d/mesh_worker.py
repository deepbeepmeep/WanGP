# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU mesh jobs on numpy arrays (xatlas UV unwrapping, fast-simplification decimation), also runnable as child processes by cleanup.py:
both libraries keep the GIL while they run, so threads would neither run them in parallel nor let GPU work proceed meanwhile.
As a script: python -I mesh_worker.py <job> <integer arguments...>, the input arrays as .npy on stdin, the output arrays as .npy on
stdout. Imports only numpy and the library of the job."""
import io
import sys

import numpy as np


def grid_parts(vertices, faces, parts, centers=True):
    """Face indices of each non-empty cell of a parts^3 grid over the bounding box of the vertices, a face going to the cell of its
    center (straight cell borders: fewer seams for the unwrapping) or, with centers=False, of its first vertex (faster on millions of
    faces; the decimation re-decimates its cut borders anyway)."""
    if parts <= 1:
        return [np.arange(len(faces))]
    # per-axis reductions and in-place arithmetic: the values of (points - low) / max(high - low, 1e-12) * parts at a fraction of the cost
    low, high = (np.array([reduce(vertices[:, axis]) for axis in range(3)]) for reduce in (np.min, np.max))
    scaled = (vertices[faces].mean(1) if centers else vertices) - low
    scaled /= np.maximum(high - low, 1e-12)
    scaled *= parts
    cells = scaled.astype(np.int64)
    del scaled
    np.minimum(cells, parts - 1, out=cells)
    cell = ((cells[:, 0] * parts + cells[:, 1]) * parts + cells[:, 2]).astype(np.uint16)
    if not centers:
        cell = cell[faces[:, 0]]
    order = np.argsort(cell, kind="stable")  # radix sort of 16-bit keys
    return np.split(order, np.flatnonzero(np.diff(cell[order])) + 1)


def cell_mesh(points, triangles, group):
    """The vertices and faces (local indices) of the faces `group`, vertices in their original order (as np.unique, without a sort)."""
    used = np.zeros(len(points), dtype=bool)
    used[triangles[group]] = True
    remap = np.cumsum(used) - 1
    return np.flatnonzero(used), remap[triangles[group]]


def unwrap_arrays(vertices, faces, resolution=0, padding=2, max_iterations=1, parts=1):
    """xatlas atlas of the mesh: (mapping [V'] original vertex of each atlas vertex, faces [F, 3] in the original face order, uvs [V', 2]
    in [0, 1] with v down). parts > 1 unwraps each cell of a parts^3 grid as a separate xatlas mesh: xatlas computes the charts of the
    meshes in parallel and its chart growing is superlinear in the mesh size (100K faces: 26-46 s whole, 1.5-1.8 s in 2^3 cells), at the
    cost of seams along the cell borders (2-8 % longer seams, same utilization)."""
    import xatlas

    groups = grid_parts(vertices, faces, parts)
    atlas = xatlas.Atlas()
    used = []
    if len(groups) == 1:
        atlas.add_mesh(vertices, faces)
    else:
        for group in groups:
            indices, local = cell_mesh(vertices, faces, group)
            atlas.add_mesh(vertices[indices], local.astype(np.uint32))
            used.append(indices)
    charts, packing = xatlas.ChartOptions(), xatlas.PackOptions()
    charts.max_iterations = max_iterations
    packing.padding = padding
    if resolution:
        packing.resolution = resolution
    atlas.generate(charts, packing)
    if atlas.atlas_count != 1:
        raise ValueError(f"xatlas split the charts into {atlas.atlas_count} atlases; raise the resolution")
    if len(groups) == 1:
        return atlas[0]
    mappings, uvs, out_faces, offset = [], [], np.empty((len(faces), 3), dtype=np.uint32), 0
    for index, (group, indices) in enumerate(zip(groups, used)):
        mapping, part_faces, part_uvs = atlas[index]
        out_faces[group] = part_faces.reshape(-1, 3) + offset
        mappings.append(indices[mapping])
        uvs.append(part_uvs)
        offset += len(mapping)
    return np.concatenate(mappings).astype(np.uint32), out_faces, np.concatenate(uvs)


def unwrap_bounded(vertices, faces, resolution=0, padding=2, max_iterations=1, max_faces=40000, workers=1):
    """Unwrap spatial regions of at most max_faces, then repack their charts into one atlas. Reports completed regions and packing.
    The child process uses the preprocessor CPU budget; xatlas owns its native threads and otherwise uses every CPU."""
    import psutil
    import xatlas

    process = psutil.Process()
    if sys.platform in ("win32", "linux"):
        process.cpu_affinity(process.cpu_affinity()[:workers])
    centers = vertices[faces].mean(1)
    groups, pending = [], [np.arange(len(faces))]
    while pending:
        group = pending.pop()
        if len(group) <= max_faces:
            groups.append(group)
        else:
            points = centers[group]
            axis = np.ptp(points, axis=0).argmax()
            middle = len(group) // 2
            order = np.argpartition(points[:, axis], middle)
            pending.extend((group[order[middle:]], group[order[:middle]]))
    del centers

    def report(completed, packing=False):
        print(f"UV_PROGRESS {completed} {len(groups) + 1} {int(packing)}", file=sys.stderr, flush=True)

    charts, packing = xatlas.ChartOptions(), xatlas.PackOptions()
    charts.max_iterations = max_iterations
    packing.padding, packing.resolution = padding, resolution
    report(0)
    mappings, uvs, local_faces = [], [], []
    for start in range(0, len(groups), workers):
        batch, used_vertices = groups[start:start + workers], []
        atlas = xatlas.Atlas()
        for group in batch:
            used, local = cell_mesh(vertices, faces, group)
            atlas.add_mesh(vertices[used], local.astype(np.uint32))
            used_vertices.append(used)
        atlas.generate(charts, packing if len(groups) == 1 else xatlas.PackOptions())
        if atlas.atlas_count != 1:
            raise ValueError(f"xatlas split the charts into {atlas.atlas_count} atlases; raise the resolution")
        if len(groups) == 1:
            mapping, part_faces, part_uvs = atlas[0]
            report(2, True)
            return used_vertices[0][mapping].astype(np.uint32), part_faces, part_uvs
        # Restore common object-space texel density before packing the independently unwrapped regions together.
        scale = np.array([atlas.width, atlas.height], dtype=np.float32) / atlas.texels_per_unit
        for index, (group, used) in enumerate(zip(batch, used_vertices)):
            mapping, part_faces, part_uvs = atlas[index]
            mappings.append(used[mapping])
            uvs.append(part_uvs * scale)
            local_faces.append(part_faces)
        del atlas
        report(start + len(batch))
    report(len(groups), True)
    atlas = xatlas.Atlas()
    # Keep the input arrays alive: xatlas identifies UV mesh instances by their input pointers.
    for part_uvs, part_faces in zip(uvs, local_faces):
        atlas.add_uv_mesh(part_uvs, part_faces)
    atlas.generate(charts, packing)
    if atlas.atlas_count != 1:
        raise ValueError(f"xatlas split the charts into {atlas.atlas_count} atlases; raise the resolution")
    out_mappings, out_uvs, out_faces, offset = [], [], np.empty((len(faces), 3), dtype=np.uint32), 0
    for index, (group, original) in enumerate(zip(groups, mappings)):
        mapping, indices, packed_uvs = atlas[index]
        out_mappings.append(original[mapping])
        out_uvs.append(packed_uvs)
        out_faces[group] = indices + offset
        offset += len(mapping)
    report(len(groups) + 1, True)
    return np.concatenate(out_mappings).astype(np.uint32), out_faces, np.concatenate(out_uvs)


def decimate_cell(points, triangles, target_faces, aggressiveness=7):
    """fast-simplification of one grid cell (points float64 [V, 3], triangles int32 [F, 3]) with its border kept, so that the cells weld
    back; target_faces counts the inner faces: two faces per border edge are added to it, else the kept border would starve the inside."""
    import fast_simplification

    first, second = triangles.T.astype(np.int64), triangles[:, [1, 2, 0]].T.astype(np.int64)
    keys = np.sort((np.minimum(first, second) * len(points) + np.maximum(first, second)).reshape(-1))  # undirected edge keys
    single = np.ones(len(keys), dtype=bool)
    single[1:] &= keys[1:] != keys[:-1]
    single[:-1] &= keys[:-1] != keys[1:]
    target = int(target_faces) + 2 * int(single.sum())
    if target >= len(triangles):  # a small cell that is mostly border: already within its share
        return points, triangles
    return fast_simplification.simplify(points, triangles, target_count=target, agg=aggressiveness, preserve_border=True)


JOBS = {"unwrap": unwrap_arrays, "unwrap_bounded": unwrap_bounded, "decimate_cell": decimate_cell}


def main(job, arguments):
    stream = io.BytesIO(sys.stdin.buffer.read())
    arrays = [np.load(stream), np.load(stream)]
    try:
        results = JOBS[job](*arrays, *arguments)
    except ValueError as error:
        sys.exit(str(error))
    output = io.BytesIO()
    for array in results:
        np.save(output, array)
    sys.stdout.buffer.write(output.getvalue())


if __name__ == "__main__":
    main(sys.argv[1], [int(value) for value in sys.argv[2:]])
