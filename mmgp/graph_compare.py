# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only comparison of actual CUDA recordings. A diagnostic hint, never permission to replay."""
import bisect
import collections
import ctypes as c
import heapq
import struct

from . import graph_arguments, graph_relocate as gr


class Unreadable(Exception):
    pass


def _ordered(lib, graph):
    # cuGraphGetNodes does not guarantee launch order. Compare dependencies in topological order.
    nodes = gr._nodes(lib, graph)
    if nodes is None:
        raise Unreadable("node list unavailable")
    edges = lib.cuGraphGetEdges_v2
    edges.argtypes = [c.c_void_p] * 5
    n = c.c_size_t()
    if edges(graph, None, None, None, c.byref(n)):
        raise Unreadable("edge list unavailable")
    src, dst = (c.c_void_p * n.value)(), (c.c_void_p * n.value)()
    data = (c.c_ubyte * 8 * n.value)()  # CUgraphEdgeData
    if n.value and edges(graph, src, dst, data, c.byref(n)):
        raise Unreadable("dependency information unavailable")
    incoming, outgoing = collections.defaultdict(list), collections.defaultdict(list)
    for a, b, d in zip(src, dst, data):
        incoming[b].append((a, bytes(d)))
        outgoing[a].append(b)
    index = {v: i for i, v in enumerate(nodes)}
    degree = {v: len(incoming[v]) for v in nodes}
    ready = [index[v] for v in nodes if not degree[v]]
    order = {}
    while ready:
        node = nodes[heapq.heappop(ready)]
        order[node] = len(order)
        yield node, tuple(sorted((order[v], d) for v, d in incoming[node]))
        for child in outgoing[node]:
            degree[child] -= 1
            if not degree[child]:
                heapq.heappush(ready, index[child])
    if len(order) != len(nodes):
        raise Unreadable("partial dependency list")


class _Addresses:
    """Give each known pointer a role and an offset. Leave unknown bytes untouched, including possible scratch addresses."""
    def __init__(self, ranges):
        self.spans = sorted((p, p + size, role) for role, p, size in ranges if size)
        self.starts = [a for a, b, role in self.spans]
        self.refs = 0
        self.uncertain = {}

    def lookup(self, value):
        i = bisect.bisect_right(self.starts, value) - 1
        if i >= 0:
            start, end, role = self.spans[i]
            if value < end:
                self.refs += 1
                return role, value - start

    def argument(self, raw, name, index):
        words = []
        for off in range(0, len(raw) - 7, 8):
            addr = struct.unpack_from("<Q", raw, off)[0]
            role = self.lookup(addr)
            if role is not None:
                kind = graph_arguments.classify(name.encode(), index, raw, off, addr)
                if kind == graph_arguments.SCALAR:
                    self.refs -= 1
                    continue
                if kind == graph_arguments.AMBIGUOUS:
                    if len(self.uncertain) < 12:
                        self.uncertain.setdefault(role[0], f"{name} argument {index} byte {off} overlaps {role[0]} + {role[1]}")
                    continue
                words.append((off, role))
        if not words:
            return raw, ()
        data = bytearray(raw)
        for offset, _ in words:
            struct.pack_into("<Q", data, offset, 0)
        return bytes(data), tuple(words)


def _kernel(lib, node, addresses, layouts):
    params = gr._KernelParams()
    if lib.cuGraphKernelNodeGetParams_v2(node, c.byref(params)) or not params.kernelParams:
        raise Unreadable("kernel parameters unavailable")
    func = gr._function(lib, params)
    if not func:
        raise Unreadable("kernel function unavailable")
    if func not in layouts:
        name = gr._kernel_name(lib, func).decode(errors="replace") or "kernel"
        sizes = []
        offset, size = c.c_size_t(), c.c_size_t()
        while True:
            result = lib.cuFuncGetParamInfo(func, len(sizes), c.byref(offset), c.byref(size))
            if result == 1:  # CUDA_ERROR_INVALID_VALUE, end of parameter list
                break
            if result or not size.value:
                raise Unreadable(f"cannot read {name} argument {len(sizes)}")
            sizes.append(size.value)
        layouts[func] = name, sizes
    name, sizes = layouts[func]
    args = []
    for i, size in enumerate(sizes):
        ptr = params.kernelParams[i]
        if not ptr:
            raise Unreadable(f"missing {name} argument {i}")
        args.append(addresses.argument(c.string_at(ptr, size), name, i))
    launch = tuple(getattr(params, field) for field, _ in params._fields_[1:8])
    return (func, name[:92]), launch, tuple(args)


def _snapshot(graph, ranges):
    lib = gr._driver()
    if not lib:
        raise Unreadable("requires the CUDA driver parameter API")
    addresses, layouts, nodes = _Addresses(ranges), {}, []
    for node, deps in _ordered(lib, graph):
        kind = c.c_int()
        if lib.cuGraphNodeGetType(node, c.byref(kind)):
            raise Unreadable("node type unavailable")
        if kind.value == gr._KERNEL:
            op = _kernel(lib, node, addresses, layouts)
        elif kind.value in (gr._MEMSET, gr._MEMCPY):
            fill = kind.value == gr._MEMSET
            params = gr._MemsetParams() if fill else gr._Memcpy3D()
            get = lib.cuGraphMemsetNodeGetParams if fill else lib.cuGraphMemcpyNodeGetParams
            if get(node, c.byref(params)):
                raise Unreadable("memory operation parameters unavailable")
            args = []
            for field, _ in params._fields_:
                v = getattr(params, field)
                if field in ("dst", "srcDevice", "dstDevice"):
                    v = addresses.lookup(v) or v
                args.append((field, v))
            op = ((None, "memset" if fill else "memcpy"), tuple(args), ())
        elif kind.value == gr._EMPTY:
            op = ((None, "empty"), (), ())
        else:
            raise Unreadable(f"node {len(nodes) + 1} has unsupported type {kind.value}, keep ordinary capture")
        nodes.append((deps, *op))
    return tuple(nodes), addresses.refs, addresses.uncertain


def _difference(a, b):
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x == y:
            continue
        label = f"node {i} ({x[1][1]})"
        if x[0] != y[0]:
            return f"{label} dependencies differ. Check streams and branch order."
        if x[1] != y[1]:
            return f"{label} vs {y[1][1]} uses different functions. Separate kernel or precision variants."
        if x[2] != y[2]:
            return f"{label} launch or copy parameters differ. Compare {x[2]} with {y[2]}."[:300]
        if tuple(len(v[0]) for v in x[3]) != tuple(len(v[0]) for v in y[3]):
            return f"{label} argument sizes differ"
    if len(a) != len(b):
        return f"node count {len(a)} vs {len(b)}. Check conditional work and fused paths."


def _arguments(reference, current):
    """Callers compare the topology first. Separate known pointer changes from untyped bytes."""
    for position, (a, b) in enumerate(zip(reference, current), 1):
        if a == b:
            continue
        for index, ((raw, refs), (other, moved)) in enumerate(zip(a[3], b[3])):
            if (raw, refs) == (other, moved):
                continue
            label = f"node {position} ({a[1][1]}) argument {index}"
            if refs != moved:
                yield "address", f"{label} reads different ranges. Compare {refs} with {moved}."[:300]
            if raw != other:
                offset = next(i for i, (x, y) in enumerate(zip(raw, other)) if x != y)
                start = offset // 4 * 4
                x, y = (int.from_bytes(v[start:start + 4], "little") for v in (raw, other))
                kind = "scalar" if len(raw) <= 4 else "untyped"
                yield kind, f"{label}, byte {offset} of {len(raw)} ({x:#x} vs {y:#x} at +{start})"


class Comparison:
    """Bounded samples per model. Keep plain values only until the diagnostics interval ends."""
    def __init__(self):
        self.groups = {}
        self.skipped = collections.Counter()
        self.samples = 0
        self.launches = {}

    def _launches(self, family, launches, nodes):
        # One byte string per distinct sequence. Keep at most one reference to a normalized
        # recording per sequence. Compare it exactly, never approve reuse from a hash.
        name = family[0]
        if isinstance(launches, str):
            self.skipped[name, "CUPTI: " + launches] += 1
            return
        key = family, launches
        group = self.launches.get(key)
        if group is None:
            if len(self.launches) >= 32:
                self.skipped[name, "launch sequence limit"] += 1
                return
            self.launches[key] = [nodes, 1, 1]
        else:
            group[1] += 1
            group[2] += nodes == group[0]

    def observe(self, manager, module, key, entry, weights, launches=None):
        name = manager.name, type(module).__name__
        if entry.graph is None:
            self.skipped[name, "recording unavailable"] += 1
            return
        if entry.graph._seeded:
            self.skipped[name, "random state"] += 1
            return
        inputs = entry.static + entry.extra_static
        shapes = tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in inputs)
        family = name, id(manager), id(type(module)), shapes
        if family not in self.groups and len(self.groups) >= 48:
            self.skipped[name, "shape group limit"] += 1
            return
        groups = self.groups.setdefault(family, [])
        ranges = []
        for n, (p, size) in weights.items():
            if isinstance(n, tuple) and len(n) == 2 and n[1] is None:
                n = n[0]
            if isinstance(n, tuple):
                label = f"{n[0]} {n[1]}" if len(n) == 2 and n[0] in ("state", "cache") else f"weight component {n}"
            else:
                label = f"weight {n}"
            ranges.append((label, p, size))
        for i, t in enumerate(inputs):
            if t.numel():
                extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
                ranges.append((f"input {i}", t.data_ptr(), extent * t.element_size()))
        try:
            nodes, refs, uncertain = _snapshot(entry.graph.raw_cuda_graph(), ranges)
        except (Unreadable, AttributeError, RuntimeError, OSError) as err:
            self.skipped[name, str(err)] += 1
            return
        if launches is not None:
            self._launches(family, launches, nodes)
        if self.add(groups, key[0], nodes, refs, uncertain, tuple(t.data_ptr() for t in inputs)) is False:
            self.skipped[name, "layout limit"] += 1

    def add(self, groups, block, nodes, refs, uncertain, buffers):
        for group in groups:
            if _difference(group["nodes"], nodes):
                continue
            group["members"].add(block)
            group["count"] += 1
            group["ambiguous"] += bool(uncertain)
            if uncertain:
                for role, detail in uncertain.items():
                    if len(group["examples"]) < 12:
                        group["examples"].setdefault(role, detail)
            if nodes == group["nodes"]:
                group["matched"] += 1
            else:
                for kind, detail in _arguments(group["nodes"], nodes):
                    group["differences"].setdefault(kind, detail)
            if buffers != group["buffers"]:
                i = next(i for i, (a, b) in enumerate(zip(buffers, group["buffers"])) if a != b)
                group["differences"].setdefault("buffer", f"static input {i} uses different storage")
            return
        if len(groups) >= 6 or self.samples >= 64:
            return False
        self.samples += 1
        groups.append(dict(nodes=nodes, refs=refs, members={block}, count=1, matched=1, differences={}, buffers=buffers,
                           ambiguous=int(bool(uncertain)), examples=dict(uncertain)))

    def report(self):
        lines = []
        if self.launches:
            lines += ["### Eager CUDA launches (CUPTI)", "",
                      "Candidates match the eager sequence of kernel functions, geometry, stream and attribute count. "
                      "The last column checks the completed CUDA graphs including dependencies and normalized arguments. "
                      "A match alone cannot authorize reuse.", "",
                      "| Model / block | Sequence | Launches | Observations | Matching first graph |",
                      "|---|---:|---:|---:|---:|"]
            for i, ((family, launches), (_, n, same)) in enumerate(self.launches.items(), 1):
                owner, block = family[0]
                lines.append(f"| {owner} / {block} | {i} | {len(launches) // 56} | {n} | {same}/{n} |")
            lines.append("")
        hints = {
            "address": "Check named weight views, input ordering and offsets.",
            "scalar": "Compare scalar settings. Include real per-layer variants in the declaration.",
            "untyped": "Check packed constants, scratch addresses and padding. Do not ignore a differing word based on its size.",
            "buffer": "Pass read-only transient prefixes through shared input buffers when safe.",
        }
        for ((owner, block), _, _, shapes), groups in self.groups.items():
            if not groups:
                continue
            lines += [f"### {owner} / {block} · {', '.join(str(s[0]) for s in shapes[:2])}", ""]
            for i, group in enumerate(groups, 1):
                nodes, count = group["nodes"], len(group["members"])
                lines.append(f"- Layout {i} has {len(nodes)} nodes across {count} block(s). "
                             f"Normalized parameters match the first recording on {group['matched']}/{group['count']} recordings "
                             f"({group['refs']} known addresses on the first).")
                if i > 1:
                    lines.append(f"  - First difference from layout 1 at {_difference(groups[0]['nodes'], nodes)}")
                for kind, detail in group["differences"].items():
                    lines.append(f"  - {detail}. {hints[kind]}")
                if group["ambiguous"]:
                    examples = group["examples"]
                    lines.append(f"  - Ambiguous packed values on {group['ambiguous']} recordings. "
                                 f"For example, {next(iter(examples.values()))}. These bytes were left unchanged.")
                    weights = [role[7:] for role in examples if role.startswith("weight ") and not role.startswith("weight component ")]
                    if any(role.startswith("weight component ") for role in examples):
                        lines.append("  - Check the quantization handler or adapter layout for packed weight components. "
                                     "Keep ordinary capture when their pointer roles cannot be established.")
                    if weights:
                        lines.append("  - Check the following overlaps against the actual kernel reads. For small, plain read-only "
                                     "parameters blocking relocation, try cuda_graph_stage_parameters and measure the copy cost. "
                                     "Possible weights include " + ", ".join(weights) + ".")
                if count == 1 and group["count"] == 1:
                    lines.append("  - Only one recording. Run with MMGP_GRAPH_TEMPLATES=0 to compare all layers.")
                if count > 1:
                    lines.append("  - Check in-place outputs, hooks and per-layer state below. After verifying the differences, "
                                 "test cuda_graph_template_key or cuda_graph_replay_key with MMGP_GRAPH_TEMPLATE_CHECK.")
            lines.append("")
        for ((owner, block), reason), count in self.skipped.items():
            lines.append(f"- {owner} / {block} skipped {count} comparisons ({reason}).")
        if not lines:
            return []
        return ["## Recorded CUDA graph comparison", "",
                "Layouts compare dependencies, functions, launch geometry, argument sizes and memory operations. "
                "Parameter comparisons replace known addresses with names and offsets. These observations cannot establish safe replay. "
                "Node numbers start at 1, arguments and offsets at 0.", "", *lines, ""]
