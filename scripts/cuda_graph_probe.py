# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Worker-only probes for diagnose_cuda_graph. No persistent changes to WanGP or MMGP."""
import collections
import ctypes as c
import hashlib
import mmap
import re
import struct
import threading
import weakref


def versions(torch, graphs):
    """Query the CUDA runtime loaded by PyTorch after normal device startup."""
    data = {"PyTorch": str(getattr(torch, "__version__", "unknown")),
            "CUDA build": getattr(getattr(torch, "version", None), "cuda", None)}
    for label, name in (("CUDA runtime", "cudaRuntimeGetVersion"), ("CUDA driver API", "cudaDriverGetVersion")):
        data[label] = "unavailable"
        if not data["CUDA build"]:
            continue
        try:
            query = getattr(graphs._cudart(), name)
            version = c.c_int()
            if query(c.byref(version)) == 0 and version.value > 0:
                data[label] = f"{version.value // 1000}.{version.value % 1000 // 10}"
        except (AttributeError, OSError, RuntimeError):
            pass
    return data


def signature(name):
    # Kernel symbols can be extremely long. Keep a discriminator for similar specializations.
    return re.sub("[^A-Za-z0-9_]", "_", name)[:88] + "-" + hashlib.sha256(name.encode()).hexdigest()[:10]


def progress(data, nodes):
    """Only a contiguous chain starting with the pre-launch sentinel is meaningful."""
    data = data[:len(nodes) + 1]
    count = len(data) - len(data.lstrip(b"\1"))
    if not count or any(data[count:]):
        return "No reliable GPU marker prefix", None
    done = count - 1
    if done == len(nodes):
        return f"All {done} node markers reached", None
    return f"{done}/{len(nodes)} node markers reached. First unconfirmed node {done + 1}", done


class Markers:
    """Order a copy of one byte to registered host RAM before and after each flat graph node.

    The private file survives a worker dying in CUDA. No host functions, recompilation, or
    synchronization within capture. This deliberately changes timing, in the locate case only.
    """
    def __init__(self, path, count):
        from mmgp import pinned
        import torch
        self.size = max(4096, ((count + 1 + 4095) // 4096) * 4096)
        with path.open("w+b") as output:
            output.truncate(self.size)
            self.view = mmap.mmap(output.fileno(), self.size)
        self.host = c.addressof(c.c_ubyte.from_buffer(self.view))
        self.registration = pinned.lock(self.view, self.host, self.size, "graph_probe")
        if self.registration is None:
            raise RuntimeError("Could not register GPU progress page")
        self.one = torch.ones(1, device="cuda", dtype=torch.uint8)
        torch.cuda.synchronize()

    def insert(self, lib, graph, nodes):
        from mmgp import graph_relocate as gr
        p = c.c_void_p
        ctx = p()
        lib.cuCtxGetCurrent.argtypes = [c.POINTER(p)]
        lib.cuGraphAddMemcpyNode.argtypes = [c.POINTER(p), p, c.POINTER(p), c.c_size_t, c.POINTER(gr._Memcpy3D), p]
        lib.cuGraphAddDependencies.argtypes = [p, c.POINTER(p), c.POINTER(p), c.c_size_t]
        check(lib.cuCtxGetCurrent(c.byref(ctx)), "context")
        copy = gr._Memcpy3D(srcMemoryType=gr._DEVICE, srcDevice=self.one.data_ptr(), srcPitch=1,
                            srcHeight=1, dstMemoryType=1, dstPitch=1, dstHeight=1, WidthInBytes=1, Height=1, Depth=1)
        # Existing edges remain. The extra chain follows a topological ordering, never driver enumeration order.
        for i in range(len(nodes) + 1):
            marker = p()
            copy.dstHost = self.host + i
            previous = c.byref(p(nodes[i-1])) if i else None
            check(lib.cuGraphAddMemcpyNode(c.byref(marker), graph, previous, int(i > 0), c.byref(copy), ctx), "marker")
            if i < len(nodes):
                check(lib.cuGraphAddDependencies(graph, c.byref(marker), c.byref(p(nodes[i])), 1), "edge")


def check(code, name):
    if code:
        raise RuntimeError(f"probe {name} driver result {code}")


def walk(lib, graph, depth=0):
    from mmgp import graph_relocate as gr, graph_compare
    if depth > 8:
        raise RuntimeError("Unexpected graph depth")
    for node, deps in graph_compare._ordered(lib, graph):
        kind = c.c_int()
        check(lib.cuGraphNodeGetType(node, c.byref(kind)), "type")
        yield node, kind.value
        if kind.value == gr._CONDITIONAL:
            params = gr._NodeParams()
            check(lib.cuGraphNodeGetParams(node, c.byref(params)), "loop")
            body = gr._ConditionalParams.from_buffer(params.union)
            for i in range(body.size):
                yield from walk(lib, body.graph_out[i], depth+1)


def arguments(params, sizes):
    if not params.kernelParams or any(not params.kernelParams[i] for i in range(len(sizes))):
        raise RuntimeError("Kernel argument unavailable")
    return tuple(c.string_at(params.kernelParams[i], n) for i, n in enumerate(sizes))


def expected_arguments(args, lookup, name=b"", rules=None):
    """Translate captured references using live named weights, independently of the native patch table."""
    expected, refs = [], []
    for index, arg in enumerate(args):
        updated = bytearray(arg)
        for offset in range(0, len(arg)-7, 8):
            original, = struct.unpack_from("<Q", arg, offset)
            found = lookup(original)
            if found is None:
                continue
            if rules is not None and rules.classify(name, index, arg, offset, original) == rules.SCALAR:
                continue
            (role, start), delta = found
            struct.pack_into("<Q", updated, offset, start + delta)
            refs.append([index, offset, role, delta, (start+delta) % 256])
        expected.append(bytes(updated))
    return tuple(expected), refs


def first_difference(expected, actual):
    for i, (a, b) in enumerate(zip(expected, actual)):
        if a != b:
            return [i, next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)]


def layout(lib, params):
    from mmgp import graph_relocate as gr
    func = gr._function(lib, params)
    if not func or not params.kernelParams:
        raise RuntimeError("Kernel layout unavailable")
    sizes, off, size = [], c.c_size_t(), c.c_size_t()
    while True:
        code = lib.cuFuncGetParamInfo(func, len(sizes), c.byref(off), c.byref(size))
        if code == 1:
            break
        check(code, "parameter")
        sizes.append(size.value)
    symbol = c.c_char_p()
    name = "unknown"
    if hasattr(lib, "cuFuncGetName") and not lib.cuFuncGetName(c.byref(symbol), c.c_void_p(func)) and symbol.value:
        name = symbol.value.decode(errors="replace")
    return name, sizes


def launch(params):
    return tuple(getattr(params, field) for field, _ in params._fields_[:8])


def patch_observer(observer):
    """Observe the bytes the native library actually gives to CUDA. Forward every setter unchanged."""
    from mmgp import graph_relocate as gr
    api = gr._patch_api()
    if not api:
        return False
    setter = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.POINTER(gr._KernelParams))
    original = c.cast(api[1], setter)

    @setter
    def observe(handle, node, params):
        if observer.active:
            try:
                observer.inspect(node, params.contents)
            except BaseException as exc:
                observer.errors.append(["observer", type(exc).__name__])
        return original(handle, node, params)

    # Every plan retains the function address. Keep the trampoline alive for the lifetime of this worker.
    gr._patch_api = lambda: (api[0], observe, *api[2:])
    return True


class Audit:
    def __init__(self, mark, path):
        self.mark, self.path = mark, path
        self.table, self.errors, self.seen = {}, [], set()
        self.active = False
        self.markers = None

    def inspect(self, node, params):
        if node not in self.table:
            self.errors.append(["unexpected setter"])
            return
        index, shape, sizes, expected = self.table[node]
        self.seen.add(node)
        if launch(params) != shape:
            self.errors.append([index, "launch"])
        else:
            diff = first_difference(expected, arguments(params, sizes))
            if diff:
                self.errors.append([index, "argument", *diff])

    def prepare(self, owner, module, key, entry):
        import torch
        from mmgp import graph_compare, graph_relocate as gr
        binding = entry.graph
        plan, base = binding.family.plan, binding.family.base
        current = owner._weight_ranges(module, key)
        spans, roles, stale = [], [], []
        for i, (name, (before, size)) in enumerate(entry.weights.items()):
            target = entry.moved.get(name, before)
            live = current.get(name)
            if live != (target, size):
                stale.append(i)
            # Use only the model's parameter name, never adapter or checkpoint names.
            label = name[0] if isinstance(name, tuple) and len(name) == 2 else "extra"
            roles.append([i, re.sub("[^A-Za-z0-9_.]", "_", str(label))[:90], size, before % 256, target % 256])
            spans.append(((i, live[0] if live else target), before, size))
        self.mark("binding", dict(roles=len(roles), stale=len(stale), examples=[roles[i] for i in stale[:6]],
                                  nodes=plan.nodes, refs=sum(plan.uses), changed=binding.changed_pointers(),
                                  conditional=plan.conditional))
        if stale:
            raise RuntimeError("Live weights disagree with the replay binding")
        torch.cuda.synchronize()
        lookup = graph_compare._Addresses(spans).lookup
        lib, raw = gr._driver(), base.raw_cuda_graph()
        # Query opaque addresses through the driver, never dereference a CUDA pointer on the CPU.
        types = collections.Counter()
        lib.cuPointerGetAttribute.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
        for (_, start), _, size in spans:
            for ptr in (start, start + size - 1):
                memory = c.c_uint()
                code = lib.cuPointerGetAttribute(c.byref(memory), 2, ptr)  # CU_POINTER_ATTRIBUTE_MEMORY_TYPE
                types[f"error-{code}" if code else str(memory.value)] += 1
        self.mark("weight_endpoints", dict(types))
        nodes, info, layouts = [], [], {}
        for node, kind in walk(lib, raw):
            nodes.append(node)
            if kind != gr._KERNEL:
                info.append([f"operation_{kind}", [], []])
                continue
            params = gr._KernelParams()
            check(lib.cuGraphKernelNodeGetParams_v2(node, c.byref(params)), "kernel")
            func = gr._function(lib, params)
            if func not in layouts:
                layouts[func] = layout(lib, params)
            name, sizes = layouts[func]
            # The standalone probe also runs against older MMGP installations without field rules.
            expected, refs = expected_arguments(arguments(params, sizes), lookup, name.encode(), getattr(gr, "graph_arguments", None))
            if refs:
                self.table[node] = (len(nodes), launch(params), sizes, expected)
            info.append([signature(name), launch(params)[1:], refs])
        self.mark("nodes", info)
        self.mark("roles", roles)
        self.mark("scan", dict(operations=len(nodes), kernels=len(layouts), patched=len(self.table),
                               refs=sum(len(row[2]) for row in info)))
        if self.path is not None:
            if plan.conditional or base._looped:
                raise RuntimeError("Expected a flat recording")
            self.markers = Markers(self.path, len(nodes))
            base.drop()
            self.markers.insert(lib, raw, nodes)
            base._build()
            self.mark("markers", len(nodes))
        self.active = True

    def before_launch(self):
        self.active = False
        missing = [v[0] for k, v in self.table.items() if k not in self.seen]
        self.mark("setters", dict(observed=len(self.seen), missing=len(missing), absent=missing[:6],
                                  differences=len(self.errors), examples=self.errors[:6]))
        if self.errors or missing:
            raise RuntimeError("Unexpected CUDA kernel binding. Stopped before launch")
        self.table.clear()
        self.mark("begin", "audited graph launch")


def normalized(entry):
    """Keep no tensors alive. Compare two independent captures by weight role, not physical slot."""
    from mmgp import graph_compare
    ranges = [(("weight", repr(key)), p, size) for key, (p, size) in entry.weights.items()]
    for i, t in enumerate(entry.static + entry.extra_static):
        if t.numel():
            extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            ranges.append((("input", i), t.data_ptr(), extent * t.element_size()))
    nodes, refs, uncertain = graph_compare._snapshot(entry.graph.raw_cuda_graph(), ranges)
    return nodes, refs, len(uncertain)


def compare_nodes(a, b):
    # Never export argument bytes, raw pointers or LoRA names. Scratch addresses normally differ.
    counts = collections.Counter()
    samples = collections.defaultdict(list)

    def diff(kind, *where):
        counts[kind] += 1
        if len(samples[kind]) < 3:
            samples[kind].append(where)

    for i, (left, right) in enumerate(zip(a, b), 1):
        symbol = signature(left[1][1])
        if left[0] != right[0]:
            diff("dependencies", i)
        if left[1] != right[1]:
            diff("function", i, symbol, signature(right[1][1]))
            continue
        if left[2] != right[2]:
            diff("launch-or-copy", i, symbol)
        if len(left[3]) != len(right[3]):
            diff("parameter-count", i, symbol)
        for j, ((x, refs), (y, other)) in enumerate(zip(left[3], right[3])):
            if refs != other:
                diff("roles", i, symbol, j)
            if x != y:
                offset = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
                diff("small-argument" if max(len(x), len(y)) <= 4 else "untyped", i, symbol, j, offset)
    return dict(nodes=[len(a), len(b)], differences=dict(counts), samples=dict(samples))


def reference(graphs, mark):
    """Force actual captures of two blocks without changing which parameters are staged."""
    original = graphs.BlockGraphs.call
    by_shape = {}
    seen = set()
    done = False

    def capture(owner, module, *args, **kwargs):
        nonlocal done
        result = original(owner, module, *args, **kwargs)
        if done or owner.name != "transformer":
            return result
        for key in owner.block_templates.values():
            entry = owner.entries.get(key)
            if entry is None or entry.seq in seen or not entry.weights or entry.pattern is None:
                continue
            seen.add(entry.seq)
            slot = owner._template_slot(key)
            image = normalized(entry)
            if slot in by_shape:
                first = by_shape[slot]
                mark("reference", dict(refs=[first[1], image[1]], ambiguous=[first[2], image[2]],
                                       **compare_nodes(first[0], image[0])))
                by_shape.clear()
                done = True
                break
            by_shape[slot] = image
        return result

    graphs.BlockGraphs._early_copy = lambda *a, **k: None
    graphs.BlockGraphs._copy_block = lambda *a, **k: None
    graphs.BlockGraphs.call = capture


def weights(owner, module, mark):
    """Check bits in the live slots against the original per-module CPU tensors, without allocating a GPU copy."""
    from mmgp import offload
    import torch
    manager = owner.manager()
    model = manager.models[owner.name]
    name = next(n for n, m in model.named_modules() if m is module)
    params = manager.blocks_of_modules.get(owner.name + "/" + name, ())
    torch.cuda.synchronize()
    checked = total = skipped = 0
    bad = []
    for index, (parent, attr, src, _, tied) in enumerate(params):
        dst = getattr(parent, attr)
        src = src.data if type(src) is torch.nn.Parameter else src
        dst = dst.data if type(dst) is torch.nn.Parameter else dst
        if tied is not None or not src.is_cpu or not dst.is_cuda:
            skipped += 1
            continue
        a, b = offload._staging_leaves(src), offload._staging_leaves(dst)
        if not a or not b or len(a) != len(b):
            skipped += 1
            continue
        for part, (cpu, gpu) in enumerate(zip(a, b)):
            if cpu.shape != gpu.shape or cpu.dtype != gpu.dtype:
                skipped += 1
                continue
            left = cpu.reshape(-1).view(torch.uint8).numpy()
            right = gpu.reshape(-1).view(torch.uint8).cpu().numpy()
            checked += 1
            total += left.size
            if not (left == right).all():
                bad.append([index, part, int((left != right).argmax())])
            del left, right
    mark("weights", dict(leaves=checked, bytes=total, skipped=skipped, differences=len(bad), examples=bad[:6]))
    if bad:
        raise RuntimeError("Staged weights differ. Stopped before replay")


def check_staged_inputs(graphs, target, mark):
    """Small scale/shift tables go through static inputs, outside the weight patch table."""
    import torch
    replay = graphs.BlockGraphs._replay

    def checked(owner, entry, leaves, extras):
        if id(entry) != target:
            return replay(owner, entry, leaves, extras)
        graphs.BlockGraphs._replay = replay
        launch = entry.graph.replay

        def verify():
            mark("begin", "checking graph input tables")
            differences = []
            total = 0
            for i, ((holder, index), static) in enumerate(zip(extras, entry.extra_static, strict=True)):
                a = holder[index].reshape(-1).view(torch.uint8).cpu()
                b = static.reshape(-1).view(torch.uint8).cpu()
                total += a.numel()
                if not torch.equal(a, b):
                    differences.append(i)
            mark("tables", dict(inputs=len(extras), bytes=total, differences=differences))
            if differences:
                raise RuntimeError("Graph input table differs. Stopped before replay")
            mark("ok", "graph input tables")
            return launch()

        entry.graph.replay = verify
        try:
            return replay(owner, entry, leaves, extras)
        finally:
            del entry.graph.replay

    graphs.BlockGraphs._replay = checked


def registration_test(graphs, mark, gated):
    """Same synchronization in both runs. Only one excludes concurrent cudaHostRegister."""
    import torch
    from mmgp import pinned
    from contextlib import nullcontext
    lock = threading.Lock()
    original = pinned.Registration.register
    replay = graphs._BlockPatches.replay
    state = dict(completed=0, busy=0, attempts=0, replays=0, attempts_during=0, gated=gated)
    active = None

    def register(reg):
        state["attempts"] += 1
        # If the stream never returns, the main thread cannot report a concurrent attempt.
        phase = active
        if phase:
            mark("overlap", dict(reservation=state["attempts"], replay=state["replays"], phase=phase, gated=gated))
        with lock if gated else nullcontext():
            state["busy"] += 1
            try:
                return original(reg)
            finally:
                state["busy"] -= 1
                state["completed"] += 1

    def run(family, binding):
        nonlocal active
        if family.base.owner is None or getattr(family.base.owner(), "name", "") != "transformer":
            return replay(family, binding)
        with lock if gated else nullcontext():
            state["replays"] += 1
            mark("registration", state)
            mark("begin", "synchronization before patch")
            torch.cuda.synchronize()
            start = state["attempts"]
            state["attempts_during"] += int(bool(state["busy"]))
            mark("begin", "patch and replay")
            active = "patch and replay"
            try:
                result = replay(family, binding)
                active = "waiting for replay"
                mark("begin", "patched replay synchronization")
                torch.cuda.synchronize()
            finally:
                active = None
            state["attempts_during"] += state["attempts"] - start
            mark("ok", "patched replay synchronization")
            mark("registration", state)
            return result

    pinned.Registration.register = register
    graphs._BlockPatches.replay = run


def install(case, graphs, mark, page):
    """Record the first early binding. The baseline uses no hooks."""
    import torch
    from mmgp import allocator
    if case == "reference":
        reference(graphs, mark)
        return
    if case in ("fenced", "pin-gate"):
        registration_test(graphs, mark, case == "pin-gate")
    audit = Audit(mark, page if case == "locate" else None) if case in ("audit", "locate") else None
    if audit and not patch_observer(audit):
        mark("probe_error", "native patch interface unavailable")
        return
    early, replay = graphs.BlockGraphs._early_copy, graphs.Graph.replay
    found = False

    def observe(owner, module, key, declaration, buffers):
        nonlocal found
        entry = early(owner, module, key, declaration, buffers)
        if entry is None or owner.name != "transformer" or found:
            return entry
        found = True
        manager = owner.manager() if owner.manager else None
        path = next((p for p, m in manager.models[owner.name].named_modules() if m is module), "") if manager else ""
        mark("early", dict(block=re.sub("[^A-Za-z0-9_.]", "_", path)[:100], kind=type(entry.graph).__name__,
                           pending=len(getattr(manager, "pins_ahead", {})), filling=len(getattr(manager, "pin_jobs", {}))))
        if allocator.active == "vmm":
            stats = allocator.stats()
            mark("memory", {k: stats[k] for k in ("allocated", "reserved", "spilled", "driver_spilled") if k in stats})
        if case == "weights":
            mark("begin", "reading staged weights")
            weights(owner, module, mark)
            mark("ok", "reading staged weights")
            check_staged_inputs(graphs, id(entry), mark)
        if audit:
            if not isinstance(entry.graph, graphs._PatchedBlock) or entry.graph.ordinary is not None:
                mark("probe_error", "first replay did not use a direct patch")
            else:
                audit.base = weakref.ref(entry.graph.family.base)
                mark("begin", "preparing node audit")
                audit.prepare(owner, module, key, entry)
                mark("ok", "preparing node audit")
        return entry

    def launch_observed(graph):
        if not audit.active or graph is not audit.base():
            return replay(graph)
        audit.before_launch()
        result = replay(graph)
        mark("begin", "waiting for audited graph")
        torch.cuda.synchronize()
        mark("ok", "audited graph completed")
        mark("verified_launch", True)
        return result

    graphs.BlockGraphs._early_copy = observe
    if audit:
        graphs.Graph.replay = launch_observed
