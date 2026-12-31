# Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Automatic VRAM preload of the models processed block by block (offload.all / offload.profile(..., autoPreload=True or a dict)):
each such model keeps in VRAM as many of its blocks as the VRAM left by its current workload allows, instead of a fixed preload. Needs the
MMGP Optimized VRAM Allocator (mmgp.allocator)."""
import collections
import dataclasses
import os
import threading
import weakref

import torch
from tqdm import tqdm

from . import allocator, cuda_graphs, memory_pressure

ONE_MB = 1 << 20
MARGIN = 512 * ONE_MB  # left free beyond the measured peak: the allocator's headroom (256 MB) and its fragmentation
MARGIN_SHARE = 0.05  # and this share of the peak, for variations between the cycles of a workload
GROW_MIN = 512 * ONE_MB  # a plan grows by at least this much (or 2 blocks), not to change for small variations of the free VRAM
PENALTY_PATIENCE = 8  # cycles without VRAM shortage or allocator recovery after which the VRAM a workload leaves free for them halves
PENALTY_PATIENCE_MAX = 1024  # a shortage after such a decrease doubles the cycles waited before the next one, up to this
PENALTY_MIN = 64 * ONE_MB  # a smaller penalty is dropped when it halves
_process_measures = {}  # with autoPreload=True: (model class, model id, structure, workload) -> peak of the activations measured, and
# (..., workload, "penalty") -> its penalty (_penalty), (..., workload, "unmeasured") -> True while its measure is the 0 set by a shortage
END_OTHER_CYCLES = True  # comparison switch: another model's load or cycle ends the cycles left open (end_open_cycles)
FIRST_MEASURE_CLEARS_PENALTY = True  # comparison switch: a workload's first measure drops the penalty of the shortages met before it (_end_cycle)
HELD_APART = True  # comparison switch: a measure leaves out the VRAM held beside the model, the plans add the VRAM held now (_planned)
ONCE_PER_LOAD_ENCODERS = ("text_encoder", "text_encoder_2")  # they encode all the prompts in one pass per load: a block kept in VRAM for another pass would
# not run again (unless _mm_pinned_pool is True: a language model that decodes token by token). Passes after the first of a load keep blocks
OPTIMISTIC = os.environ.get("MMGP_OPTIMISTIC", "1") != "0"  # comparison switch: a workload not measured yet keeps blocks in VRAM from its first pass, OPTIMISTIC_ROOM left to its activations until
# its first blocks show them (_correct), and what a cycle measures leaves the weights out (allocator.work_peak). False: the budget's preload until
# that pass measured its activations, and no measure of a cycle that keeps blocks
LOADING_PLAN = os.environ.get("MMGP_LOADING_PLAN", "1") != "0"  # comparison switch, with OPTIMISTIC: the pinned RAM and the file cache are given to blocks that the plan
# leaves out of VRAM from the model's load on (offload._pool_wanted, _plan_cached), instead of once the blocks kept in VRAM no longer change
OPTIMISTIC_ROOM = 256 * ONE_MB  # VRAM left free by such a plan when its first pass starts (the allocator's headroom): that pass keeps no more blocks than its plan, which
# follows what its blocks show to need while few of them arrived
GRAPH_ROOM = 128 * ONE_MB  # OPTIMISTIC: more left free where blocks of a model with CUDA graphs are to be recorded: what is left of the first pass, and
# the passes whose plan grows (blocks in VRAM stay without it: the memory of their graphs is there)
RECORD_FIRST_PASS = os.environ.get("MMGP_RECORD_FIRST_PASS", "1") != "0"  # comparison switch, with OPTIMISTIC: the CUDA graphs of the blocks of an optimistic pass are
# recorded in it (each after the eager call that tunes its kernels), and replayed in the next one; False: in the pass after it
LM_AHEAD = os.environ.get("MMGP_LM_AHEAD", "1") != "0"  # switch, with OPTIMISTIC: 0: the language model decoders (passes of a token, stages of several blocks) keep the planning
# before it (their budget's preload until measured)
LARGE_BLOCK, LARGE_SHARE = 1.3, 0.25  # OPTIMISTIC: tower blocks this much larger than the median, if they weigh less than this share of the towers, are the first to keep
# a model with CUDA graphs plans beside the most VRAM the other models held at the start of its last HELD_CYCLES cycles: a block that leaves
# VRAM comes back on new tensors, whose graphs are captured again, so a share of VRAM that comes and goes between its passes (the voice, a
# refiner and a decoder taking turns with a live avatar's backbone: its plan swung between 14 and 18 of 26 blocks at every pass, 4 blocks
# captured again at each) is not planned for; more VRAM held now counts at once
HELD_CYCLES = 4
ROOM_KEPT = 320 * ONE_MB  # OPTIMISTIC: what a plan leaves free once passes ran (the allocator's headroom and a margin): more blocks come into what a pass left beyond
ROOM_STAY = 64 * ONE_MB  # OPTIMISTIC: after a pass without a shortage that left this much VRAM free, the blocks in VRAM stay, whatever its measures say (small
# variations of the VRAM held beside the model): they just ran so
_planners = weakref.WeakSet()  # the AutoPreload objects of the process
_settings = []  # register_setting


def finished_input_block(manager, model_id, owner):
    """At a returning model's input request, distinguish finished streamed weights from the tower and its planned preload."""
    auto = manager.auto_preload
    if auto is None or not auto.resumed(model_id) or manager.models.get(model_id) is not owner or manager.cpu_blocks.get(model_id) is not None:
        return False, None
    loaded = manager.loaded_blocks[model_id]
    if loaded is not None and loaded in auto.rare(model_id) and loaded not in auto.planned(model_id) and loaded not in auto.plans[model_id].order:
        return True, loaded
    return True, None


def single_pass_encoder(manager, model_id):
    """Check at use time. A language model registered as a text encoder may switch to token decoding."""
    return model_id in ONCE_PER_LOAD_ENCODERS and not getattr(manager.models[model_id], "_mm_pinned_pool", False)


def token_model(model, model_id):
    """Include dense LM engines, even with CPU computation or adaptive experts disabled."""
    return (model_id == "llm_model" or model_id != "vae" and getattr(model, "_mm_pinned_pool", None) is True
            or hasattr(model, "_mm_cpu_compute_reserve") or hasattr(model, "_mm_runtime_vram")
            or hasattr(model, "_lm_engine_mmgp") or hasattr(model, "_lm_engine_adaptive_experts"))


def residency_preference(model, model_id=None):
    """Model hint or default. Check again at pass entry as an encoder may start decoding."""
    value = getattr(model, "_mm_residency_preference", None)
    if value is None:
        return "vram" if model_id == "vae" or token_model(model, model_id) else "auto"
    value = str(value).lower()
    if value not in ("auto", "vram", "ram"):
        raise ValueError("_mm_residency_preference must be 'auto', 'vram' or 'ram'")
    return value


def pool_preference(manager, plan):
    """One eligibility rule for ordinary layers, with or without a separate expert stream.
    None leaves dynamic VRAM growth alone. Overflow may still use the normal pinned pool."""
    from . import read_ahead
    mid = plan.model_id
    if (getattr(manager, "profile_no", None) != 0 or read_ahead.direct_mode() != "auto"
            or mid in manager.cuda_graphs or plan.stages or not manager.async_transfers
            or not manager.auto_preload.planning(mid) or manager.auto_preload._once(mid)
            or mid not in manager.pool_models or not manager._pool_admits(mid)
            or manager._pool_limit(mid) is not None or plan.order.keys() <= plan.protected):
        return None
    pref = residency_preference(manager.models[mid], mid)
    return None if pref == "vram" else pref


def end_open_cycles(manager=None, model_id=None):
    """A model is loaded or starts a cycle: the cycles the other models left open end here (all offload objects). A cycle's measure is
    the process' allocation peak since it started, and a measure only grows: left open, the VRAM of the next model's work (a
    generation beside a language model kept loaded, a vision tower) would count as their activations for good, and their next plans
    would keep fewer blocks."""
    if not END_OTHER_CYCLES:
        return
    for planner in list(_planners):
        for plan in list(planner.plans.values()):
            if plan.workload is not None and not (planner.manager is manager and plan.model_id == model_id):
                planner._end_cycle(plan)


def register_setting(provider):
    """provider() (hashable): a setting of the application that changes the activations of the blocks whatever their inputs (e.g. how their
    attention is cut), as it is now: they are measured apart for each of its values."""
    _settings.append(provider)


def _van_der_corput(n):
    x, f = 0.0, 0.5
    while n:
        if n & 1:
            x += f
        n >>= 1
        f /= 2
    return x


def even_order(count):
    """0..count-1 in an order whose every prefix is spread evenly over the range (van der Corput positions, nearest free index)."""
    order, free, n = [], list(range(count)), 0
    while free:
        target = _van_der_corput(n) * count
        best = min(free, key=lambda i: (abs(i - target), i))
        free.remove(best)
        order.append(best)
        n += 1
    return order


def _interleave(towers):
    """The blocks of the towers ([(name, size), ...] in the order they run), each tower in its even order, the towers sharing the ranks in
    proportion to their sizes."""
    orders = [[floors[i] for i in even_order(len(floors))] for floors in towers]
    totals = [sum(size for _, size in floors) or 1 for floors in towers]
    taken, positions, ranking = [0] * len(towers), [0] * len(towers), []
    while True:
        candidates = [t for t in range(len(towers)) if positions[t] < len(orders[t])]
        if not candidates:
            return ranking
        t = min(candidates, key=lambda t: ((taken[t] + orders[t][positions[t]][1]) / totals[t], t))
        name, size = orders[t][positions[t]]
        positions[t] += 1
        taken[t] += size
        ranking.append(name)


def ranked_blocks(towers, slow=()):
    """towers: [[(block name, size), ...] in the order they run, ...]. The block names in the order they are kept in VRAM: the slow ones first
    (not pinned), then the others, each group spread evenly across the towers in proportion to their sizes."""
    return [name for in_slow in (True, False) for name in _interleave([[(name, size) for name, size in floors if (name in slow) == in_slow] for floors in towers])]


def workload(args, kwargs):
    """Number of elements of the largest input tensor of a block (one level of lists, tuples, dicts and dataclasses): the workload of a
    cycle."""
    largest = 0
    for value in (*args, *kwargs.values()):
        if isinstance(value, (list, tuple)):
            items = value
        elif isinstance(value, dict):
            items = value.values()
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):  # e.g. the arguments of each modality of LTX-2's blocks
            items = [getattr(value, field.name) for field in dataclasses.fields(value)]
        else:
            items = (value,)
        for item in items:
            if torch.is_tensor(item):
                largest = max(largest, item.numel())
    return largest


class _Plan:
    """The blocks of a model and what it keeps in VRAM."""
    def __init__(self, model_id, model_class, towers, base, others=(), ahead=False, priority=()):
        self.model_id, self.towers, self.base, self.others = model_id, towers, base, list(others)
        self.priority = tuple(name for name in priority if name in dict(towers))
        self.ahead = ahead  # planned from its first pass on (OPTIMISTIC)
        self.sizes = {name: size for _, floors in towers for name, size in floors}
        self.largest = max(self.sizes.values())  # the slots of the streamed blocks are sized for the towers (larger blocks get buffers of their own)
        self.sizes.update(self.others)
        self.ranking = self.ranked()
        self.identity = (model_class, model_id, len(self.sizes), sum(self.sizes.values()))  # another quantization or model is measured again
        self.follow_settings()
        self.first = towers[0][1][0][0]  # entering the first block of the first tower starts a cycle
        self.startup = frozenset()  # optional secondary entry points for the first cycle after loading
        self.final = towers[-1][1][-1][0]  # once the last block of the last tower ran, the pass is over (done) until the next cycle starts
        if self.priority:
            primary = dict(towers)[self.priority[0]]
            self.first, self.final = primary[0][0], primary[-1][0]
        self.done = False
        self.floor = 0  # number of ranked blocks preloaded for an unknown workload (the model's budget)
        self.protected = frozenset()  # explicit preload stays ahead of optional placement, subject to VRAM pressure
        self.block_policy = self.block_identity = self.block_key = self.block_hint = None
        self.timing_events = []
        self.pool_limited = False
        self.placed_pins = None
        self.decoder = False
        self.pending = set()  # blocks of the plan that become preloaded when they have been transferred
        self.reported = None  # the plan last printed: blocks that never run (e.g. an encoder unused by this workload) stay pending
        self.previous = set()  # the blocks kept in VRAM when the model was last unloaded: they come back with it as far as they fit
        self.last_work = None  # the workload of its last cycle
        self.last = None  # block that ran last
        self.workload = None  # of the cycle running, None between cycles
        self.cycles = (0, 0)  # use stamps (memory_pressure.stamp) at the start of its last two cycles, the previous one first
        self.held = 0  # VRAM allocated beside its weights and the reclaimable VRAM when its cycle started: other models, caches, the pipeline's tensors
        self.min_weights = 0  # least VRAM held by the model's weights during the cycle
        self.grew = False  # blocks were kept during the cycle: its peak is not a measure of the activations
        self.short = False  # the VRAM ran short during the cycle: the pressure callback released blocks of the plan
        self.cut_since_load = False  # VRAM shortages released blocks of it since it was loaded: what a pass leaves free is no longer taken as room for more
        self.cut = False  # the pressure callback released blocks during the cycle (an optimistic one is not short: it costs no penalty)
        self.relink = False  # blocks were released by the pressure callback: to chain again with the streamed blocks
        self.slow = set()  # blocks not pinned: staged through RAM at each transfer, the first to keep in VRAM
        self.recoveries = None  # the allocator's recoveries when a cycle with blocks kept in VRAM started (None: no block kept)
        # the cycle running measures a new workload with the budget's preload: the next one may keep other blocks. True from its load until its
        # first cycle: a graph recorded before it (a warmup) would run with the plan of its last workload, without its hooks starting the cycle
        self.measuring = True
        self.passed = False  # its first cycle since it was loaded has started
        self.workload_of = workload  # or the model's _auto_preload_workload(args, kwargs): its own grouping of the inputs into workloads
        self.cap = None  # or the model's _auto_preload_max: the most VRAM its weights may hold (base, blocks kept, slots of the streamed ones)
        self.margin = MARGIN  # or the model's _auto_preload_margin: left free beyond its measured peaks (e.g. passes replayed by CUDA graphs vary less)
        self.state_room = 0  # after all weights, shared by resident records and dynamic streaming slots
        self.store_room = 0  # first pass only, for a complete required ring after every planned weight
        self.state_plan = {}  # its dynamic state rings -> the groups of blocks they keep in VRAM, planned with its blocks (_fit)
        self.state_short = False  # the state its rings kept in VRAM was released under pressure during the cycle
        self.optimistic = False  # the cycle running was planned without a measure of its activations
        self.forgiving = False  # the same, or it records the model's CUDA graphs for the first time: a shortage changes its plan, for no penalty
        self.guess = 0  # the activations its optimistic plan leaves room for
        self.checks = {floors[min(2, len(floors) - 1)][0] for _, floors in towers}  # the third block of each tower: what an optimistic plan keeps is printed
        self.order = {name: index for index, name in enumerate(name for _, floors in towers for name, _ in floors)}  # the order the blocks run
        # when the cycle started: VRAM beside the weights, memory_pressure.given and freed, state of its rings
        self.work_start = self.given_start = self.freed_start = self.state_start = 0
        self.loras, self.lora_key = {}, None  # VRAM of the LoRA copies of each block, beside its weights
        self.settling = 0  # passes left in which the plan may grow by any number of blocks: those that follow an optimistic one, without CUDA graphs
        self.held_seen = collections.deque(maxlen=HELD_CYCLES)  # VRAM held beside the model at the start of its last cycles (with CUDA graphs)
        self.stages = False  # its blocks run in stages of several (runtime.resident_runs)
        self.start = frozenset()  # the blocks an optimistic cycle planned to keep as it started
        self.expected = None  # from its load to its first cycle: the blocks that cycle is expected to keep in VRAM
        self.placed = None  # the blocks kept in VRAM the last time the other blocks were given their places (offload._plan_cached)
        self.ran, self.passes, self.runs = set(), 0, {}  # the blocks of the pass running, the whole passes counted and those in which each block ran
        self.rare = frozenset()  # the blocks that run in less than half of the passes (before the first step or after the last one): the last to keep
        self.before_tower = frozenset()  # blocks seen outside the tower before entering it on the current pass
        self.restored = None  # from a load that brought it back for its last workload (that workload) until its first cycle (resumed)

    def follow_settings(self):
        # at a load or the start of a cycle: the key of its measures (register_setting)
        self.structure = (*self.identity, *(provider() for provider in _settings))

    def ranked(self, slow=()):
        """The order the blocks are kept in VRAM: those outside the towers first (embeddings, heads, short stacks: each runs at every pass as a
        block of the towers does, and keeping it frees no slot), then those of the towers (ranked_blocks): the few that are larger than the
        others first (unquantized blocks before a quantized stack), since the slots of the streamed blocks are then sized for the others."""
        sizes = sorted(size for _, floors in self.towers for _, size in floors)
        large = {name for _, floors in self.towers for name, size in floors if size > LARGE_BLOCK * sizes[len(sizes) // 2]} if self.ahead else set()
        if sum(self.sizes[name] for name in large) > LARGE_SHARE * sum(sizes):
            large = set()
        ranking = ranked_blocks([floors for _, floors in self.towers], slow)
        ranking = [name for name in ranking if name in large] + [name for name in ranking if name not in large]
        if self.priority:
            rank = {name: index for index, tower in enumerate(self.priority) for name, _ in dict(self.towers).get(tower, ())}
            ranking.sort(key=lambda name: rank.get(name, len(self.priority)))
        return [name for name, _ in self.others] + ranking


class AutoPreload:
    def __init__(self, manager, model_ids, verbose_level=1, measures=None, fixed_ids=()):
        """manager: the offload object, once its models are hooked and their budgets planned (tune_preloading). The preload of each model
        becomes the same number of ranked blocks, kept for the workloads not measured yet. measures: the dictionary that keeps the measures
        (None: kept for the process). fixed_ids: models whose budget's preload stays as planned, except under VRAM pressure: their preloaded
        blocks then leave the VRAM rather than the allocation spilling into RAM, until the model is unloaded."""
        self.manager, self.verbose = manager, verbose_level
        self.measures = _process_measures if measures is None else measures
        self.plans = {}
        self.fixed = {}  # the plans of the fixed preloads (manual budgets): plan.manual is their preload, restored at each load
        self.thread = None  # the thread running the blocks, the only one that may change the plans
        self.dropping = False
        self.window = manager.prefetch_window if manager.prefetch_window is not None else 2  # fixed: the slots do not change with the plans
        for model_id in model_ids:
            plan = self._new_plan(model_id)
            if plan is not None:
                self.plans[model_id] = plan
                plan.floor = len(manager.preloaded_blocks_per_model.get(model_id, {}))
                self._set(plan, plan.ranking[:plan.floor])
        for model_id in fixed_ids:
            plan = self._new_plan(model_id)
            if plan is not None and manager.preloaded_blocks_per_model.get(model_id):
                plan.manual = dict(manager.preloaded_blocks_per_model[model_id])
                self.fixed[model_id] = plan
        _planners.add(self)
        if self.plans or self.fixed:
            memory_pressure.register(self)
            if self.plans and self.verbose >= 1:
                print(f"Automatic VRAM preload of {', '.join(repr(model_id) for model_id in self.plans)}: the blocks kept in VRAM follow the VRAM left by each workload")

    def close(self):
        memory_pressure.unregister(self)

    def after_pinning(self):
        """The RAM is pinned: the blocks that are not pinned are the first to keep in VRAM (those of the models of the pinned pool are pinned
        as they stream, those of a model pinned for good when they first run: neither is slow). Nothing is in VRAM yet."""
        m = self.manager
        for plan in self.plans.values():
            plan.slow = set() if plan.model_id in m.pool_models else {name for name in plan.sizes if m._block_items(plan.model_id + "/" + name)[2] is None and not m._promised(plan.model_id + "/" + name)}
            plan.ranking = plan.ranked(plan.slow)
            self._set(plan, plan.ranking[:plan.floor])

    def _new_plan(self, model_id):
        m = self.manager
        towers = []
        for tower_name in m.towers_per_model.get(model_id) or ():
            prefix = model_id + "/" + tower_name
            floors = sorted((int(name[len(prefix):]), name[len(model_id) + 1:], size) for name, size in m.blocks_of_modules_sizes.items() if name.startswith(prefix) and name[len(prefix):].isdigit())
            if floors:
                towers.append((tower_name, [(name, size) for _, name, size in floors]))
        if not towers:
            return None
        # the other blocks (a Sequential, a list of fewer layers than a tower), but those the model loads only while they run
        separate = getattr(m.models[model_id], "_offload_separate_blocks", ())
        excluded = {name for _, floors in towers for name, _ in floors} | set(separate)
        others = [(name[len(model_id) + 1:], size) for name, size in m.blocks_of_modules_sizes.items() if name.startswith(model_id + "/") and size and name[len(model_id) + 1:] not in excluded]
        model = m.models[model_id]
        token_passes = not LM_AHEAD and token_model(model, model_id)
        ahead = OPTIMISTIC and not m.in_place and not token_passes  # (a shared-memory GPU uses the allocator's counter for its models' working memory)
        plan = _Plan(model_id, type(model).__name__, towers, m.blocks_of_modules_sizes.get(model_id, 0), others, ahead, getattr(model, "_preload_towers", ()))
        plan.window = min(self.window, getattr(model, "_mm_prefetch_limit", self.window))
        startup = getattr(model, "_preload_startup_towers", ())
        if startup and ahead and RECORD_FIRST_PASS and model_id in m.cuda_graphs:
            plan.startup = frozenset(floors[0][0] for name, floors in towers if name in startup and floors[0][0] != plan.first)
        plan.workload_of = getattr(m.models[model_id], "_auto_preload_workload", None) or workload
        plan.cap = getattr(m.models[model_id], "_auto_preload_max", None)
        plan.margin = getattr(m.models[model_id], "_auto_preload_margin", MARGIN)
        plan.transient = max((m.blocks_of_modules_sizes.get(model_id + "/" + name, 0) for name in separate), default=0)
        return plan

    def _penalty(self, key):
        """[bytes, clean cycles, patience, probing] of a workload, kept with its measures: the VRAM its plans leave free beyond the measured
        peak after VRAM shortages (the blocks they released) and allocator recoveries (a block each), which halves after `patience` cycles without
        either; a shortage after such a decrease (probing) doubles the patience. The measured peak itself only grows, from real peaks."""
        return self.measures.setdefault((*key, "penalty"), [0, 0, PENALTY_PATIENCE, False])

    def _state_penalty(self, key):
        """[bytes, clean cycles] of a workload, kept with its measures once the state of the model's rings was released under pressure: the
        VRAM that state leaves free since, which halves after PENALTY_PATIENCE cycles without such a release; None before any."""
        return self.measures.get((*key, "state_penalty"))

    def _planned(self, key, held=0):
        # the VRAM a workload needs beside the weights (None until measured): its measured activations, the VRAM held beside the model now
        # (other models' bases and caches, e.g. a parked language model's, the pipeline's tensors: a model loaded or gone since the measure
        # changes it, which its plans then follow rather than finding it through VRAM shortages) and its penalty
        peak = self.measures.get(key)
        return None if peak is None else peak + (held if HELD_APART else 0) + self.measures.get((*key, "penalty"), (0,))[0]

    def _weights(self, plan, preloaded):
        """VRAM of the model's weights with these blocks preloaded: its base, the blocks and the slots of the blocks streamed, and the state
        its rings keep in VRAM (mmgp.state_ring), which the measures of its activations leave out as they leave out its weights."""
        streamed = len(preloaded) < len(plan.sizes)  # (the measures of a plan not optimistic only)
        experts = sum(residency.nbytes for residency in self.manager.expert_residency.values())
        return (plan.base + sum(plan.sizes[name] for name in preloaded) + ((plan.window + 1) * plan.largest if streamed else 0) + experts
                + self.manager.state_bytes(plan.model_id))

    def _state_units(self, plan):
        """The dynamic state rings of the model that hold state (mmgp.state_ring, resident="dynamic"), and their groups of blocks in the
        order they are kept in VRAM: each ring's groups spread evenly, the rings (the branches of a guidance) sharing the ranks in proportion
        to their sizes."""
        rings = sorted((ring for ring in self.manager.state_rings if ring.dynamic and ring.model_id == plan.model_id and ring.stored), key=lambda ring: ring.serial)
        return rings, _interleave([[((ring, group), ring.group_bytes) for group in range(ring.groups)] for ring in rings])

    def _size(self, plan, name):
        return plan.sizes[name] + plan.loras.get(name, 0)

    def _shuttles(self, plan, ranking):
        # the VRAM of the slots of the streamed blocks and their LoRA copies, after each number of blocks of the ranking kept (those that rarely run are streamed)
        slots, lora = len(self.manager.block_slots.get(plan.model_id) or ()) or self.manager.pipelined_window(plan.model_id) + 1, max(plan.loras.values(), default=0)
        largest = max((plan.sizes[name] for name in plan.rare if name in plan.order), default=0) if ranking is not plan.ranking else 0
        shuttles = [0] * (len(ranking) + 1)
        for index in range(len(ranking), -1, -1):
            if index < len(ranking) and ranking[index] in plan.order:
                largest = max(largest, plan.sizes[ranking[index]])
            shuttles[index] = slots * (largest + lora) if largest else 0
        return shuttles

    def _lora_sizes(self, plan):
        """The VRAM of the copies of the adapters active beside each block kept in VRAM, read once per set of adapters."""
        m = self.manager
        model = m.models[plan.model_id]
        adapters, data = getattr(model, "_loras_active_adapters", None), getattr(model, "_loras_model_data", None)
        key = (tuple(adapters), id(data), len(data)) if adapters and data else None
        if key == plan.lora_key:
            return
        plan.lora_key, plan.loras = key, {}
        for name in plan.sizes if key is not None else ():
            modules = {parent: data[parent] for parent, *_ in m.blocks_of_modules[plan.model_id + "/" + name] if parent in data}
            if m.lora_parents:
                m._include_parent_loras(modules, data)
            plan.loras[name] = sum(t.numel() * t.element_size() for module in modules.values() for adapter in adapters if module.get(adapter) is not None
                                   for t in list(module[adapter])[:4] if torch.is_tensor(t))

    def _fit(self, plan, peak, work):
        """The longest prefix of the ranking, less the blocks that rarely run (unless every block fits), that fits beside a peak of activations,
        with the base and the slots of the streamed blocks. Only after every weight fits do dynamic rings share the remaining
        state_room with the other rings. Their pressure penalty never shrinks the weights' budget."""
        stats = allocator.stats()
        target = stats["reserved"] + allocator.room() - peak - plan.margin - int(MARGIN_SHARE * peak)
        resuming = self.manager.graph_bytes_to_resume(plan.model_id)
        if resuming:  # the CUDA graphs kept while it was unloaded take their memory back at their first call (its passes then run there): as good as taken
            target = min(target, stats["reserved"] + allocator.room() - self._held(plan) - resuming - ROOM_KEPT - self.measures.get((*plan.structure, work, "penalty"), (0,))[0])
        if plan.cap is not None:
            target = min(target, plan.cap)
        whole = plan.base + sum(plan.sizes.values()) + sum(plan.loras.values())
        rings, units = self._state_units(plan)
        plan.state_plan = {ring: set() for ring in rings}
        # _held leaves current expert copies out. They give way to ordinary weights, but not to optional KV.
        experts = sum(residency.nbytes for residency in self.manager.expert_residency.values())
        key = (*plan.structure, work)
        penalty = (self._state_penalty(key) or (0,))[0]
        plan.state_room = 0 if self.measures.get((*key, "unmeasured")) else max(0, target - whole - experts - penalty)
        # Every dynamic ring needs at least one group's worth of memory even if nothing is resident.
        slots = sum(ring.slot_bytes for ring in rings)
        target -= slots
        if whole <= target:
            if rings:
                classic = sum(ring.resident_bytes for ring in self.manager.state_rings
                              if ring.model_id == plan.model_id and not ring.dynamic)
                room = plan.state_room - classic - slots
                for ring, group in units:
                    # Only a complete ring can omit its slots. Keep existing slots bound to graphs.
                    final = (len(plan.state_plan[ring]) + 1) * ring.count == ring.blocks
                    cost = ring.group_bytes - (ring.slot_bytes if final and ring.slots is None else 0)
                    if cost <= room:
                        plan.state_plan[ring].add(group)
                        room -= cost
            return list(plan.ranking)
        # With streamed weights all rings stream. No cache group can displace a weight, even a rarely used one.
        plan.state_room = 0
        ranking = [name for name in plan.ranking if name not in plan.rare] if plan.rare else plan.ranking
        shuttles, used = self._shuttles(plan, ranking), plan.base
        for index, name in enumerate(ranking):
            used += self._size(plan, name)
            if used + shuttles[index + 1] > target:
                return ranking[:index]
        return list(ranking)

    def _encoder(self, model_id):
        return single_pass_encoder(self.manager, model_id)

    def _once(self, model_id):
        """A text encoder that leaves VRAM after its pass: its first pass streams beyond the preload of its budget."""
        return self._encoder(model_id)

    def _estimated(self, plan, work, held):
        """The VRAM that a workload not measured yet needs beside the weights, as _planned gives it, None if unknown: that of the smallest
        larger workload measured (its activations bound it)."""
        if not plan.ahead or not isinstance(work, int):
            return None
        larger = [peak for size, peak in sorted(self._measured(plan).items()) if size >= work]
        return larger[0] + held if larger else None

    def _measured(self, plan):
        # the workloads of the model measured, for those that are sizes -> their activations
        return {key[-1]: peak for key, peak in self.measures.items() if len(key) == len(plan.structure) + 1 and key[:-1] == plan.structure and isinstance(key[-1], int)
                and not self.measures.get((*key, "unmeasured"))}

    def _first_guess(self, plan, work):
        """The activations that a workload not measured yet is left room for: OPTIMISTIC_ROOM with the plan's margin, or more when more is known:
        what its cycles showed without measuring it, the activations of the largest smaller workload measured, or those of this workload on
        another model of the same class and size (the second transformer of a model in two stages)."""
        key = (*plan.structure, work)
        known = [self.measures[(*key, "seen")]] if (*key, "seen") in self.measures else []
        known += [peak for _, peak in sorted(item for item in self._measured(plan).items() if isinstance(work, int) and item[0] < work)[-1:]]
        known += [peak for key, peak in self.measures.items() if len(key) == len(plan.structure) + 1 and key[0] == plan.structure[0] and key[2:] == (*plan.structure[2:], work)]
        return max([OPTIMISTIC_ROOM - plan.margin, *known])

    def _activations(self, plan, ended=False):
        """The peak of VRAM allocated beside all weights since the cycle started, above what was allocated then (what the parked models gave of
        theirs is no longer there, the state its own rings added is planned apart). ended: the next cycle starts: above what is allocated now
        if it is more (what its CUDA graphs recorded in this cycle keep is held from now on, no longer activations)."""
        start = plan.work_start - memory_pressure.given + plan.given_start + max(0, self.manager.state_bytes(plan.model_id) - plan.state_start)
        return max(0, allocator.work_peak() - (max(start, allocator.probe_now()) if ended else start))

    def _graph_room(self, plan):
        # what the graphs still to record may take: all of them, or those of the blocks to come of an optimistic pass that records them
        if not plan.ahead or plan.model_id not in self.manager.cuda_graphs:
            return 0
        done = len(plan.ran) / len(plan.sizes) if RECORD_FIRST_PASS and plan.optimistic and plan.workload is not None else 0
        return int(GRAPH_ROOM * max(0, 1 - done))

    def _count_pass(self, plan):
        """A pass ended: the blocks outside most passes (an encoder of the prompt, a head of the last step) are the last to keep. Those in VRAM of a
        model with CUDA graphs count as run: a stage of several blocks replays them without their hooks."""
        if plan.model_id in self.manager.cuda_graphs:
            plan.ran.update(self.manager.preloaded_blocks_per_model[plan.model_id])
        if 2 * len(plan.ran) >= len(plan.sizes):
            plan.passes += 1
            for name in plan.ran:
                plan.runs[name] = plan.runs.get(name, 0) + 1
            plan.rare = frozenset(name for name in plan.sizes if 2 * plan.runs.get(name, 0) < plan.passes)
        plan.ran = set()

    def _fit_seen(self, plan, ranking, left=None):
        """The blocks that fit beside what the model's passes really take, once some of its blocks ran: the VRAM reserved now (activations,
        caches and fragmentation included) less the blocks of the model and the slots in it, its CUDA graphs still to record added: a prefix of ranking.
        The reserved VRAM does not shrink by itself between two blocks: only what left VRAM since the pass started may wait in the cache. left: what
        stays free instead of the margin and the room for graphs (a whole pass ran, with its graphs: nothing is still to be seen)."""
        m, model_id, prefix = self.manager, plan.model_id, plan.model_id + "/"
        preloaded, slots, stats = m.preloaded_blocks_per_model[model_id], m.block_slots.get(model_id, ()), allocator.stats()
        here = {name for name in preloaded if m.block_in_vram(model_id, name)}
        here |= {name for name in (*(entry[len(prefix):] for entry in m.inflight if entry.startswith(prefix)), m.loaded_blocks[model_id]) if name in plan.sizes}
        here -= {slot[1][len(prefix):] for slot in slots if slot[1] is not None}
        weights = sum(self._size(plan, name) for name in here) + m.slot_bytes(model_id)
        # what is reserved but for these weights stays taken, all the VRAM left is theirs but for the margin
        if left is None:
            # Transferring a large input into the graph leaves no freed input range
            # for the eager tail. Keep the plan's normal margin until that tail runs.
            adopted = getattr(m.cuda_graphs.get(model_id), "adopted_input", None)
            margin = plan.margin if adopted is not None and adopted() is not None else min(plan.margin, ROOM_KEPT)
            left = self._graph_room(plan) + margin
        target = allocator.room() + weights - left + self._reclaimable(plan)
        target -= m.graph_bytes_to_resume(model_id)  # as good as taken
        target += min(memory_pressure.freed - plan.freed_start, stats["reserved"] - stats["allocated"])
        if plan.cap is not None:
            target = min(target, plan.cap - plan.base)
        if ranking is plan.ranking and sum(plan.sizes.values()) + sum(plan.loras.values()) <= target:
            return list(ranking)
        names = [name for name in ranking if name not in plan.rare]
        shuttles, used, count = self._shuttles(plan, names), 0, 0
        for name in names:
            used += self._size(plan, name)
            if used + shuttles[count + 1] > target:
                break
            count += 1
        return names[:count]

    def _keep_within(self, plan, fit, names):
        """Of names (in VRAM or planned to be), those that weigh no more than the blocks of fit: the blocks in VRAM first, where they are (their
        CUDA graphs read them there), then those to come in their order: the lowest ranked of those leave the plan first."""
        m, model_id = self.manager, plan.model_id
        # kept, or on their way to buffers of their own, which the next block's load makes kept
        slots = {slot[1] for slot in m.block_slots.get(model_id, ())}
        arrived = {name for name in plan.pending if name in (plan.last, m.loaded_blocks[model_id]) or model_id + "/" + name in m.inflight}
        current = {*m.preloaded_blocks_per_model[model_id], *(name for name in arrived if model_id + "/" + name not in slots)}
        return self._within(plan, self._bytes(plan, fit), current.intersection(names), names)

    def _bytes(self, plan, names):
        return sum(self._size(plan, name) for name in names)

    def streamed_expert_room(self, model_id):
        """Room for expert copies made as a dense pass runs. The allocator already holds the
        ring and the activation peak seen so far. Reserve all ordinary blocks still to come."""
        plan = self.plans.get(model_id)
        if (plan is None or not plan.ahead or plan.workload is None or len(plan.ran) < 2
                or plan.short or plan.cut or len(self.planned(model_id)) != len(plan.sizes)):
            return 0
        policy = self.policy(model_id)
        if policy is not None and policy.preference == "auto" and not policy.placement_ready():
            # The next completed sample can still select host streaming.
            # Keep the ring transient until we know which placement to grow.
            return 0
        key = (*plan.structure, plan.workload)
        measured = self._planned(key, plan.held)
        extra = 0 if measured is None else max(0, measured - plan.held - self._activations(plan))
        margin = max(plan.margin, getattr(self.manager.models[model_id], "_mm_expert_margin", 0))
        # A separate block can run again before the next ring opens, while expert copies persist.
        return max(0, allocator.room() - self._bytes(plan, plan.pending) - plan.transient - margin - extra - self._graph_room(plan))

    def _within(self, plan, room, first, more=()):
        """The blocks of first, then of more, each in the order of the ranking, that weigh no more than room. What fits (_fit) gives the bytes to keep in
        VRAM, not which blocks: those that are there stay, whatever their ranks (they are a prefix of the ranking only at first: they arrived
        or left as the VRAM allowed), rather than leave for others of the same size."""
        wanted = set()
        for names in (first, more):
            for name in plan.ranking:
                if name in names and name not in wanted and self._size(plan, name) <= room:
                    room -= self._size(plan, name)
                    wanted.add(name)
        return [name for name in plan.ranking if name in wanted]

    def _correct(self, plan, block_name):
        """Blocks of an optimistic cycle ran (block_name comes): the plan keeps what fits beside what they showed, by streaming blocks still to
        come: no allocation has to find its VRAM in the weights. Blocks that arrived leave only if those alone do not fit, now, between two
        blocks (each is transferred once in this pass)."""
        m, model_id = self.manager, plan.model_id
        current = m.preloaded_blocks_per_model[model_id]
        before = set(current) | plan.pending
        # the blocks it started with and that did not run yet (nor are on their way to a slot) may come back: what the first blocks of a tower took beside its graphs is theirs again
        allowed = before.union(name for name in plan.start.difference(plan.ran) if model_id + "/" + name not in m.inflight)
        wanted = self._keep_within(plan, self._fit_seen(plan, plan.ranking), allowed)
        if plan.store_room and len(wanted) < len(plan.sizes):
            # Early allocations of a required bank must give way before the first weight streams.
            plan.store_room = 0
            for ring in list(m.state_rings):
                if ring.dynamic and ring.model_id == model_id and ring.stored:
                    ring.plan(())
            wanted = self._keep_within(plan, self._fit_seen(plan, plan.ranking), allowed)
        wanted = self._pool_placement(plan, wanted, current)
        if before.issuperset(wanted) and len(wanted) == len(before):
            if block_name in plan.checks:
                self._report(plan, len(wanted), f"{self._activations(plan) / ONE_MB:0.0f} MB of activations so far")
            return
        dropped = [name for name in current if name not in wanted]
        plan.pending = {name for name in wanted if name not in current}
        if dropped:
            self._evict(plan, dropped)
        if LOADING_PLAN:
            plan.placed = self.planned(model_id)
            m.plan_places(model_id)
        if dropped:
            index = plan.order[block_name]
            ahead = [*m.inflight, *(m.ring.jobs if m.ring is not None else ())]
            if all(plan.order.get(entry.split("/", 1)[1], index) >= index for entry in ahead if entry.startswith(model_id + "/")):
                self._link(plan)  # nothing is transferred or staged yet for the next pass: they join its chain
                plan.relink = False
        if block_name in plan.checks:
            self._report(plan, len(wanted), f"{self._activations(plan) / ONE_MB:0.0f} MB of activations so far", dropped=len(dropped))

    def _evict(self, plan, names):
        """Blocks kept in VRAM leave it during a pass, after they ran (streamed at the next one): not in the chain of the streamed blocks yet."""
        m, model_id = self.manager, plan.model_id
        self.dropping = True
        try:
            m.transfer_stream.wait_stream(torch.cuda.current_stream())  # their memory may still be read by the work queued
            before = allocator.stats()["allocated"]
            for name in names:
                m.gpu_unload_blocks(model_id, name)
                del m.preloaded_blocks_per_model[model_id][name]
            memory_pressure.freed += max(0, before - allocator.stats()["allocated"])
            plan.relink = True
        finally:
            self.dropping = False

    def _shrink(self, plan, need):
        """The VRAM is short by need bytes in an optimistic cycle: the blocks its plan may keep, those that arrived first (the lowest ranked leave),
        then those to come that fit beside them."""
        m, model_id, prefix = self.manager, plan.model_id, plan.model_id + "/"
        preloaded, slots = m.preloaded_blocks_per_model[model_id], m.block_slots.get(model_id, ())
        held = {name for name in preloaded if m.block_in_vram(model_id, name)}
        held |= {name for name in (*(entry[len(prefix):] for entry in m.inflight if entry.startswith(prefix)), m.loaded_blocks[model_id], plan.last) if name in plan.sizes}
        in_slots = {slot[1][len(prefix):] for slot in slots if slot[1] is not None}
        target = sum(self._size(plan, name) for name in held - in_slots) + m.slot_bytes(model_id) - need
        return set(self._within(plan, target - self._shuttles(plan, plan.ranking)[0], set(preloaded), plan.pending))

    def _report(self, plan, kept, reason, dropped=0):
        if self.verbose >= 1 and (kept, None) != plan.reported:
            plan.reported = (kept, None)
            current = self.manager.preloaded_blocks_per_model[plan.model_id]
            tqdm.write(f"Automatic VRAM preload of '{plan.model_id}': {kept} of its {len(plan.sizes)} blocks to keep in VRAM "
                       f"({len(current)} preloaded, {len(plan.pending)} pending, {dropped} dropped, {reason})")

    def before_load(self, model_id):
        """The model is about to load: the blocks that its first cycle is expected to keep in VRAM, beside the activations measured for its
        last workload or OPTIMISTIC_ROOM: what its load plans for the others (pinned RAM, file cache) leaves them out."""
        plan = self.plans.get(model_id)
        if plan is None:
            return
        plan.follow_settings()
        if not (plan.ahead and LOADING_PLAN):
            return
        held = self._held(plan)
        peak = None if plan.last_work is None else self._planned((*plan.structure, plan.last_work), held)
        if peak is None:
            # a language model decoder declares the context cache its runtime allocates once its weights are loaded (_mm_runtime_vram)
            peak = held + max([OPTIMISTIC_ROOM - plan.margin, *self._measured(plan).values(), getattr(self.manager.models[model_id], "_mm_runtime_vram", OPTIMISTIC_ROOM - plan.margin)])
        state = plan.state_plan, plan.state_room
        fit = plan.ranking[:plan.floor] if self._once(model_id) else self._fit(plan, peak, plan.last_work)
        plan.expected = frozenset(self._within(plan, self._bytes(plan, fit), plan.previous, fit))
        # A required bank may reserve the first block before its hook opens the first cycle.
        plan.store_room = max(0, plan.state_room - self._graph_room(plan)) if len(fit) == len(plan.sizes) and not self._once(model_id) else 0
        plan.state_plan, plan.state_room = state

    def planned(self, model_id):
        """The blocks of the model in VRAM or planned to be."""
        plan, kept = self.plans.get(model_id), frozenset(self.manager.preloaded_blocks_per_model[model_id])
        if plan is None or not (plan.ahead and LOADING_PLAN):
            return kept
        return kept.union(plan.pending if plan.expected is None else plan.expected)

    def rare(self, model_id):
        """The blocks of the model that run in few of its passes."""
        plan = self.plans.get(model_id)
        return frozenset() if plan is None or not (plan.ahead and LOADING_PLAN) else plan.rare

    def planning(self, model_id):
        """Whether the model's plan is made from its load and its first pass on: its other blocks are given their places with it."""
        plan = self.plans.get(model_id)
        return plan is not None and plan.ahead and LOADING_PLAN

    def resumed(self, model_id):
        """From a load that brought the model back for a workload it measured until its first cycle: the CUDA graphs kept for the stages of its
        base, whose weights that load put where they stay, may replay (the plan of that cycle may still move blocks: their graphs wait for
        it, settled). Not a model run by stages over its blocks, which replay without the hooks that start the cycle."""
        plan = self.plans.get(model_id)
        return plan is not None and plan.restored is not None and not plan.stages

    def settled(self, model_id):
        """False while the model runs a cycle measuring a new workload: the blocks it keeps in VRAM (where its weights are) may change at the
        next cycle. The plan of an optimistic one only changes for blocks still to come (_correct)."""
        plan = self.plans.get(model_id)
        if plan is None or not plan.measuring:
            return True
        return RECORD_FIRST_PASS and plan.optimistic and plan.workload is not None and not plan.stages

    def own_buffer(self, model_id, block_name):
        """A block transferred into a buffer of its own rather than a shared slot: a block to keep in VRAM once transferred, or any block while
        the plan keeps all of its own (the slots, sized for the blocks of the towers, would only hold the blocks loaded while they run)."""
        plan = self.plans.get(model_id)
        return plan is not None and (block_name in plan.pending or len(self.manager.preloaded_blocks_per_model[model_id]) + len(plan.pending) == len(plan.sizes))

    def keeps_all(self, model_id, block_name):
        """block_name is transferred to stay in VRAM, as every block of the model: an idle slot of the streamed blocks may become its buffer
        (the slots serve no streamed block any more)."""
        plan = self.plans.get(model_id)
        return plan is not None and block_name in plan.pending and len(self.manager.preloaded_blocks_per_model[model_id]) + len(plan.pending) == len(plan.sizes)

    def keep(self, model_id, block_name):
        """Called when the block that ran last is about to be unloaded: True keeps it in VRAM, preloaded from now on (it was transferred
        into a buffer of its own; one that got a shared slot before it was planned keeps that slot when every block stays in VRAM, otherwise
        it is kept when it is transferred again)."""
        plan = self.plans.get(model_id)
        if plan is None or block_name not in plan.pending:
            return False
        m, entry = self.manager, model_id + "/" + block_name
        if any(slot[1] == entry for slot in m.block_slots.get(model_id, ())) and (not self.keeps_all(model_id, block_name) or m.adopt_slot(model_id, plan.sizes[block_name], entry) is None):
            return False
        plan.pending.discard(block_name)
        m.preloaded_blocks_per_model[model_id][block_name] = plan.sizes[block_name]
        self._link(plan)
        self._complete_loras(model_id, entry)
        plan.grew = plan.grew or not plan.ahead
        return True

    def policy(self, model_id):
        residency = getattr(self.manager, "expert_residency", {}).get(model_id)
        if residency is not None:
            return getattr(getattr(residency, "stream", None), "policy", None)
        plan = self.plans.get(model_id)
        return plan.block_policy if plan is not None else None

    def _stream_to_pool(self, model_id):
        policy = self.policy(model_id)
        return policy is not None and policy.pool

    def pin_target(self, model_id):
        """Total tower bytes desired in the pinned pool. None leaves its usual policy in charge."""
        policy = self.policy(model_id)
        plan = self.plans.get(model_id)
        if policy is not None:
            # With every ordinary block already accounted for in VRAM the
            # pool has no tower candidates. Opening a dense stream must not
            # turn the load's None into 0 and discard its warm cache plan.
            if (plan is not None and policy is not plan.block_policy
                    and len(self.planned(model_id)) == len(plan.sizes)):
                return None
            return policy.pin_target
        if (plan is not None and plan.expected is not None and model_id not in self.manager.expert_residency
                and pool_preference(self.manager, plan) is not None):
            # The preload can schedule the next streamed block before its first
            # forward hook. Leave it in the ring until we know the workload.
            return 0
        return None

    def _pool_placement(self, plan, wanted, current=()):
        # Restrict only optional growth. Do not put back a block the activation
        # estimate or a pressure callback removed, or evict one mid-pass.
        policy = self.policy(plan.model_id)
        if policy is None or not policy.pool:
            return wanted
        if policy is plan.block_policy and policy.preference == "auto" and len(wanted) == len(plan.sizes):
            return wanted
        kept = [name for name in wanted if name in current or name in plan.protected or name not in plan.order]
        # If the ring cannot feed every block and the pinned pool cannot make up
        # the difference, retain the shortfall in the existing preload order.
        short = getattr(policy, "min_vram", 0) - sum(plan.sizes[n] for n in kept if n in plan.order and n not in plan.protected)
        if short > 0:
            locked = getattr(policy, "locked", ())
            for name in sorted(wanted, key=locked.__contains__):
                if name not in kept:
                    kept.append(name)
                    short -= plan.sizes[name]
                    if short <= 0:
                        break
        if len(kept) < len(wanted):
            plan.pool_limited = True
        return kept

    def on_block(self, model_id, block_name, args, kwargs):
        """Called before each module of a block of the model runs: entering the first block starts a cycle. Not while a graph stage
        is prepared or captured: the weights stay where the stage found them (a stage may span several blocks)."""
        plan = self.plans.get(model_id)
        if plan is None:
            fixed = self.fixed.get(model_id)
            if fixed is not None and not cuda_graphs.recording():
                self.thread, fixed.last = threading.get_ident(), block_name
                if fixed.relink:  # blocks released under pressure: chained again with the streamed ones, outside the allocation that released them
                    self._drop(fixed, [])
            return
        if cuda_graphs.recording():
            return
        last, plan.last, plan.done = plan.last, block_name, False
        plan.ran.add(block_name)
        # A secondary tower may run first on load. Give it a real plan before its
        # first graph call. Later audio/conditioning bursts do not split video passes.
        opening = not plan.passed and block_name in plan.startup and not plan.stages
        if (block_name != plan.first and not opening) or last == block_name:
            if (last != block_name and block_name in plan.order and plan.workload is not None
                    and len(plan.ran) > (2 if plan.decoder else 1)
                    and (plan.optimistic or plan.pending and self._stream_to_pool(model_id))):
                self._correct(plan, block_name)
            if last != block_name and plan.ahead and LOADING_PLAN and plan.placed_pins != self.pin_target(model_id):
                self.manager.plan_places(model_id)
            return
        self.thread = threading.get_ident()
        end_open_cycles(self.manager, model_id)
        plan.decoder = token_model(self.manager.models[model_id], model_id)
        plan.freed_start, structure = memory_pressure.freed, plan.structure
        previous = plan.workload  # None: ended before (another model ran, the model was unloaded)
        clean = not (plan.short or plan.cut) and (plan.recoveries is None or allocator.stats()["recoveries"] == plan.recoveries)
        restored, plan.restored = plan.restored, None
        self._end_cycle(plan, ended=True)
        if plan.ahead:
            early = frozenset(plan.ran).difference(plan.order, [block_name])  # ran before its first block since it was loaded, or since its last pass
            if len(plan.towers) == 1 and plan.window and not self._encoder(model_id):
                plan.before_tower = early
                if early and not plan.passed:
                    self._wrap(plan)
            if not opening:
                self._count_pass(plan)
            plan.ran.add(block_name)
        plan.follow_settings()
        if plan.structure != structure:  # its passes before say nothing about this one
            previous = None
        plan.cut = False
        plan.cycles = (plan.cycles[1], memory_pressure.stamp())
        loaded = self.manager.loaded_blocks[model_id]
        if loaded is not None and self.keep(model_id, loaded):  # the last block streamed to grow a plan: no streamed block retires it any more
            self.manager.loaded_blocks[model_id] = None
        # Secondary inputs are not the primary tower's workload. Never feed them
        # to its custom estimator or use their peak as a bound for a video pass.
        work = ("startup", block_name, workload(args, kwargs)) if opening else plan.workload_of(args, kwargs)
        if plan.ahead:
            self._lora_sizes(plan)
        held = plan.held = self._held(plan)  # (what the measures of this cycle leave out)
        if model_id in self.manager.cuda_graphs:
            plan.held_seen.append(held)
            held = max(plan.held_seen)
        peak = self._planned((*plan.structure, work), held)
        held_bytes = held if HELD_APART else 0  # (in peak: reported apart from the activations)
        estimated = peak is None
        if estimated:
            peak = self._estimated(plan, work, held)
        once, plan.passed = not plan.passed and self._once(model_id), True
        guessed = plan.optimistic
        plan.optimistic = peak is None and plan.ahead and not once and plan.floor < len(plan.sizes)
        if plan.optimistic:
            plan.start = frozenset()
            plan.rare |= early  # nothing to keep of them in this pass: the next one tells whether they run at each (_count_pass)
            stats = allocator.stats()
            if stats["reserved"] - stats["allocated"] > GROW_MIN:
                torch.cuda.empty_cache()  # what the work before it left cached would count as taken (_fit_seen)
            plan.guess = self._first_guess(plan, work)
            peak = held + plan.guess
        plan.state_plan, plan.state_room = {}, 0
        plan.forgiving = plan.optimistic or guessed and previous == work
        wanted = plan.ranking[:plan.floor] if peak is None or once else self._fit(plan, peak + (0 if plan.optimistic else self._graph_room(plan)), work)
        current = self.manager.preloaded_blocks_per_model[model_id]
        experts = self.manager.expert_residency.get(model_id)
        stream = getattr(experts, "stream", None)
        planned_stream = stream is not None and stream.ahead and stream.file_banks is not None and not experts.elastic
        if (planned_stream and previous == work and plan.ahead and not estimated and not once
                and len(current) < len(plan.sizes)):
            # A long Auto stream can return activation space to the driver before
            # or while opening its next ring. _fit_seen assumes it is still reserved.
            # Prefer resident blocks within the measured budget. A partial first
            # placement can already occupy the margin needed by the next pass.
            plan.forgiving = False
            wanted = self._within(plan, self._bytes(plan, wanted), set(current) - plan.rare, wanted)
        elif plan.forgiving and not plan.optimistic and peak is not None:  # its first pass just ran: its blocks stay where they are
            fit, held = self._fit_seen(plan, plan.ranking, ROOM_KEPT if RECORD_FIRST_PASS else None), (set(current) | plan.pending) - plan.rare
            # what comes in addition: the blocks outside the towers that the first pass could not keep (they ran before it), any block without graphs to record again
            wanted = self._keep_within(plan, fit, held.union(name for name in fit if name not in plan.order or not self._graph_room(plan)))
        elif plan.optimistic:
            wanted = self._within(plan, self._bytes(plan, wanted), current, wanted)
        elif plan.ahead and peak is not None and not once:
            held, room, same = {name for name in current if name not in plan.rare or name in wanted}, self._bytes(plan, wanted), clean and previous == work
            # (or they came back for this workload and its graphs kept have their memory again, where its passes run: the VRAM left is what they leave)
            if (same or previous is None and restored is not None and restored == work and self.manager.graphs_live(model_id)) and allocator.room() >= ROOM_STAY:  # they just ran so
                stay = self._bytes(plan, held)
            else:
                state = plan.state_plan, plan.state_room
                stay = self._bytes(plan, self._fit(plan, peak, work))
                plan.state_plan, plan.state_room = state
            left = ROOM_KEPT + self._penalty((*plan.structure, work))[0]
            if same and not plan.cut_since_load and len(wanted) < len(plan.sizes) and allocator.room() > left:  # what that pass left free, less its penalty
                room = max(room, self._bytes(plan, self._fit_seen(plan, plan.ranking, left)))
            kept = self._within(plan, max(room, stay), held)
            grown = self._within(plan, room, kept, [name for name in plan.ranking if name not in plan.rare or name in wanted])
            wanted = grown if len(grown) > len(kept) else kept
        # A change in placement preference can restore even a small number of
        # blocks. The normal growth threshold only filters fluctuations in room.
        restore_pool, plan.pool_limited = plan.pool_limited, False
        wanted = self._pool_placement(plan, wanted)
        if len(current) < len(plan.sizes) or len(wanted) < len(plan.sizes):
            for residency in self.manager.expert_residency.values():
                if not (residency.elastic and residency.placed_once):  # an elastic placement makes the room of the blocks out by its rounds and under pressure: its experts stay
                    residency.unload(reset=False)
        missing = [name for name in wanted if name not in current]
        dropped = [name for name in current if name not in wanted]
        if dropped or plan.relink:
            self._drop(plan, dropped)
        # A GPU producer can avoid a round trip on the first pass only for an entire bank beside
        # the full weight plan and graph reserve. Optional caches still require measured room.
        plan.store_room = 0
        if estimated and peak is not None and not once and len(wanted) == len(plan.sizes):
            plan.store_room = max(0, plan.state_room - (self._graph_room(plan) if plan.optimistic else 0))
            plan.state_room = 0
            # Keep existing placements within the estimate, without promoting from RAM yet.
            for ring, groups in plan.state_plan.items():
                groups.intersection_update(group for group in range(ring.groups)
                                           if all(block in ring.resident for block in ring._group(group)))
        elif peak is None or once or len(wanted) < len(plan.sizes):
            plan.state_room = 0
            plan.state_plan = {ring: () for ring in self.manager.state_rings
                               if ring.dynamic and ring.model_id == model_id and ring.stored}
        for ring, groups in plan.state_plan.items():
            ring.plan(groups)
        plan.state_plan = {}
        # small growths are skipped (variations of the free VRAM), not that of blocks not pinned (left out when the pressure callback stopped a
        # growth): each one streamed costs a copy through RAM at every step, nor those of the passes after an optimistic one (settling)
        plan.settling = 0 if model_id in self.manager.cuda_graphs else 3 if plan.optimistic else max(0, plan.settling - 1)
        if restore_pool or plan.pending or plan.settling or plan.forgiving or len(wanted) == len(plan.sizes) or sum(plan.sizes[name] for name in missing) >= max(GROW_MIN, 2 * plan.largest) or not plan.slow.isdisjoint(missing):
            plan.pending = set(missing)
        if plan.optimistic:
            plan.start = frozenset(plan.pending)
        report = (len(current) + len(plan.pending), None if peak is None else round(peak / ONE_MB))
        if self.verbose >= 1 and not plan.optimistic and (dropped or plan.pending) and (dropped or report != plan.reported):
            plan.reported = report
            penalty = self.measures.get((*plan.structure, work, "penalty"), (0,))[0]
            activations = 0 if peak is None else peak - penalty - held_bytes
            measured = "the budget's preload until measured" if peak is None else f"{activations / ONE_MB:0.0f} MB of activations measured" + \
                       (f", {held_bytes / ONE_MB:0.0f} MB held by other models and pipeline buffers" if held_bytes else "") + \
                       (f", {penalty / ONE_MB:0.0f} MB more left free after VRAM shortages" if penalty else "")
            # The rounded total can change even when its separately rounded parts look identical.
            if report[1] is not None:
                measured += f", {report[1]} MB total beside weights"
            tqdm.write(f"Automatic VRAM preload of '{model_id}': {report[0]} of its {len(plan.sizes)} blocks to keep in VRAM "
                       f"({len(current)} preloaded, {len(plan.pending)} pending, {len(dropped)} dropped, {measured})")
        if len(current) + len(plan.pending) == len(plan.sizes):
            self._free_slots(plan)
        # A long expert stream can already be filling the cache chosen at load.
        # Replanning an identical set of blocks would discard its bank selection.
        if plan.placed is None and plan.expected is not None and planned_stream:
            plan.placed = plan.expected
        plan.expected = None
        if plan.ahead:
            self.manager.pass_started(model_id, not (plan.optimistic or guessed))
        if plan.ahead and LOADING_PLAN and ((placed := self.planned(model_id)) != plan.placed or plan.placed_pins != self.pin_target(model_id)):
            plan.placed = placed
            self.manager.plan_places(model_id)
        if experts is not None:
            experts.prepare()
        # a workload not measured yet: its first measure may change the blocks kept (a text encoder: its estimate serves each new prompt)
        measuring = peak is None or plan.optimistic or estimated and plan.ahead and not self._encoder(model_id) and not RECORD_FIRST_PASS
        plan.workload, plan.last_work, plan.grew, plan.measuring = work, work, False, measuring and plan.floor < len(plan.sizes)
        plan.min_weights = self._weights(plan, current)
        # (not in the first pass since a load that brought its blocks back: a block run before the first one, a token refiner, is still in VRAM
        # when the slots of the streamed blocks get theirs again, and an allocation waits for its memory: once, not a sign that the plan is too large)
        plan.recoveries = allocator.stats()["recoveries"] if (current or plan.pending) and not plan.forgiving and restored is None else None
        allocator.mark_reset()
        if plan.ahead:
            allocator.work_reset()
            plan.work_start, plan.given_start, plan.state_start = allocator.probe_now(), memory_pressure.given, self.manager.state_bytes(model_id)

    def after_block(self, model_id, block_name):
        """Called after each block of the model ran: after the last block of its last tower, its pass is over until its next cycle starts."""
        plan = self.plans.get(model_id)
        if plan is not None and not cuda_graphs.recording():
            plan.done = block_name == plan.final

    def _between_passes(self, plan):
        """A VRAM shortage between the model's passes comes from other work (the pipeline's tensors of a next generation while the model
        stays loaded): it ends the cycle left open, unmeasured, and costs the workload no penalty."""
        if plan.done and plan.workload is not None:
            plan.grew = plan.grew or not plan.ahead
            self._end_cycle(plan)
        return plan.done

    def on_load(self, model_id):
        """The model comes back to VRAM: the blocks it kept when it left come back with it, at once as its base does, as far as they fit
        beside the activations measured for its last workload (its next cycle adjusts them to its workload). Otherwise they would stream at
        its first step and be kept one by one as they run, which also leaves its CUDA graph stages waiting for them."""
        self.thread = threading.get_ident()  # the thread loading the model runs its blocks (another one may have run them before)
        plan = self.plans.get(model_id)
        if plan is None:
            return
        plan.measuring, plan.passed, plan.cut_since_load = True, False, False  # until its first cycle
        peak = None if plan.last_work is None else self._planned((*plan.structure, plan.last_work), self._held(plan))
        plan.restored = plan.last_work if peak is not None and plan.ahead else None
        if not plan.previous:
            if plan.ahead and plan.expected is not None and plan.floor:  # its budget's preload, as far as it fits beside what its runtime will take
                floor = plan.ranking[:plan.floor]
                self._set(plan, self._within(plan, self._bytes(plan, plan.expected), floor))
            return
        if peak is not None:
            fit, floor = self._fit(plan, peak, plan.last_work), set(plan.ranking[:plan.floor])
            back = self._within(plan, self._bytes(plan, fit), plan.previous) if plan.ahead else plan.previous.intersection(fit)
            self._set(plan, [name for name in plan.ranking if name in floor or name in back])
        plan.previous = set()

    def on_unload(self, model_ids):
        """The models left the VRAM: their measures are kept, their preload is back to their budget's for the next load."""
        for model_id in model_ids:
            plan = self.plans.get(model_id)
            if plan is not None:
                self._end_cycle(plan)
                plan.block_policy = None
                plan.placed_pins = None
                if plan.ahead:
                    self._count_pass(plan)
                plan.before_tower = frozenset()
                plan.state_room, plan.store_room, plan.state_plan = 0, 0, {}
                plan.last, plan.pending, plan.expected, plan.placed, plan.restored = None, set(), None, None, None
                kept = set(self.manager.preloaded_blocks_per_model[model_id])
                plan.previous = set() if self._once(model_id) else kept
                self._set(plan, plan.ranking[:plan.floor])
            fixed = self.fixed.get(model_id)
            if fixed is not None and len(self.manager.preloaded_blocks_per_model[model_id]) != len(fixed.manual):  # released under pressure
                fixed.last, fixed.relink = None, False
                self.manager.preloaded_blocks_per_model[model_id] = dict(fixed.manual)  # the whole manual preload at the next load
                self._link(fixed)

    def on_state_pressure(self, plan, released):
        """Reduce the workload's cache allowance after a spill. Its weights keep their budget."""
        if self._between_passes(plan):
            return
        work = plan.workload if plan.workload is not None else plan.last_work
        if work is not None:
            self.measures.setdefault((*plan.structure, work, "state_penalty"), [0, 0])[0] += released
        plan.store_room = 0
        plan.state_room, plan.state_short, plan.grew = max(0, plan.state_room - released), True, True

    def on_state_change(self, model_id):
        """The state the model's rings keep in VRAM changed (mmgp.state_ring): the cycle running does not measure its activations."""
        plan = self.plans.get(model_id)
        if plan is not None and plan.workload is not None:
            plan.grew = True
            plan.min_weights = min(plan.min_weights, self._weights(plan, self.manager.preloaded_blocks_per_model[model_id]))

    def on_expert_change(self):
        # The allocator peak is shared by co-tenants. A cycle spanning a change
        # in expert residency cannot measure activation memory independently.
        for model_id, plan in self.plans.items():
            if plan.workload is not None:
                plan.grew = plan.grew or not plan.ahead  # (expert copies are weights)
                plan.min_weights = self._weights(plan, self.manager.preloaded_blocks_per_model[model_id])

    def on_pressure(self, need, parked=False):
        """The allocator found the VRAM short (without its lock): the plans stop growing, and the preloaded blocks of the models loaded leave
        the VRAM, the least recently used models first (memory_pressure.stamp: an idle co-tenant before the model running), the lowest ranked
        first in a model, except the block running. They are streamed again when they run (chained again at the next cycle), and the penalty
        of the workload grows by what was released (_penalty): its next plans leave that memory free instead of growing back into the same
        shortage at every step. A fixed preload keeps that much less until the model is unloaded. parked: the offload object is parked
        (offload.park): called from any thread, nothing of its models runs, and its measures and penalties stay as they are."""
        m, freed = self.manager, 0
        if not parked and self.thread is None and any(model_id in self.plans or model_id in self.fixed for model_id in m.active_models_ids):
            self.thread = threading.get_ident()  # no cycle ran yet: the thread loading the models is the one that runs their blocks
        # nor while any CUDA graph is captured on this thread's stream (a model's own graphs): unloading blocks would invalidate the capture (a
        # parked object's blocks are not part of the graph recorded). The warmup before a capture runs eagerly: it releases blocks as any call
        # does, except those of the stage being recorded, whose weights it reads where they are
        if self.dropping or need <= 0 or torch.cuda.is_current_stream_capturing() or not parked and (threading.get_ident() != self.thread or (cuda_graphs.recording() if cuda_graphs.LEGACY_SHORTAGES else cuda_graphs.capturing())):
            return 0
        # beside a running pass, what was missing plus a margin for its activations still to come; for a graph being prepared, what was
        # missing only: its allocations are once, a later one that runs short asks again
        need += 0 if cuda_graphs.recording() and not cuda_graphs.LEGACY_SHORTAGES else MARGIN
        for model_id in sorted(m.active_models_ids, key=lambda model_id: m.used.get(model_id, 0)):
            plan = self.plans.get(model_id) or self.fixed.get(model_id)
            if plan is None:
                continue
            self._between_passes(plan)
            preloaded = m.preloaded_blocks_per_model[model_id]
            first_pass = plan.forgiving and plan.workload is not None and not parked  # its plan was a guess: the blocks that fit stay, whichever arrived
            stay = self._shrink(plan, need - freed) if first_pass else ()
            plan.pending = {name for name in stay if name not in preloaded}
            plan.store_room = plan.state_room = 0  # no new admissions while weights give way
            read = () if parked else cuda_graphs.recorded_blocks(m.models[model_id], [name for name in plan.ranking if name in preloaded])
            copying = getattr(m, "restore_loading", None)
            victims = [name for name in reversed(plan.ranking) if name in preloaded and name not in read and model_id + "/" + name != copying
                       and (parked or name != plan.last and model_id + "/" + name not in m.prefetch_futures)]
            victims.sort(key=lambda name: name in stay)  # (stable: those not to keep first)
            if not victims:
                continue
            if not parked:  # (parked: its work finished when it was parked)
                m.transfer_stream.wait_stream(torch.cuda.current_stream())  # their memory may still be read by the work queued
            released = 0
            for name in victims:  # the blocks of a model being loaded that are not transferred yet free nothing: they all stay out
                in_vram = m.block_in_vram(model_id, name)
                if in_vram and freed + released >= need and not (first_pass and name not in stay):
                    continue
                m.gpu_unload_blocks(model_id, name)
                del preloaded[name]
                released += plan.sizes[name] if in_vram else 0
            freed += released
            plan.min_weights = min(plan.min_weights, self._weights(plan, preloaded))
            plan.cut = plan.cut or not parked
            plan.cut_since_load = plan.cut_since_load or not parked
            plan.relink = True  # back in the chain of the streamed blocks at the next cycle, not inside an allocation
            if plan.workload is not None and not first_pass:  # the plan was too large for this workload: its next plans leave the memory released free
                key = (*plan.structure, plan.workload)
                if key not in self.measures:  # measured from now on: not the budget's preload again (its cycles keep blocks, unmeasured)
                    self.measures[key], self.measures[(*key, "unmeasured")] = 0, True
                self._penalty(key)[0] += released
                plan.short = True
            if freed >= need:
                break
        if freed:
            tqdm.write(f"VRAM preload: VRAM short, {freed / ONE_MB:0.0f} MB of preloaded blocks released" + (" (parked models)" if parked else ""))
        return freed

    def finish_pass(self, model_id):
        """End this model's last measurement before a pipeline stage without its own preload cycle."""
        plan = self.plans.get(model_id)
        if plan is not None and plan.workload is not None:
            self._end_cycle(plan)

    def on_park(self):
        """The offload object is parked (offload.park): the cycles of its models end here, measured; what other models take from them while
        parked does not count against their workloads."""
        for plan in list(self.plans.values()):
            self._end_cycle(plan)

    def _held(self, plan):
        """VRAM allocated beside the model's weights now in VRAM (its base, its blocks, the slots allocated, expert copies, the state its rings
        keep in VRAM) and beside the reclaimable VRAM: other models, caches, the pipeline's tensors."""
        m, model_id = self.manager, plan.model_id
        base = m.blocks_of_modules.get(model_id, ())[-1:]  # in VRAM once loaded (not yet when the model is about to load)
        weights = (plan.base if base and getattr(base[0][0], base[0][1]).is_cuda else 0) + sum(self._size(plan, name) for name in m.preloaded_blocks_per_model[model_id] if m.block_in_vram(model_id, name))
        if plan.loras:
            weights += sum(plan.loras.get(entry.split("/", 1)[1], 0) for entry in m.inflight if entry.startswith(model_id + "/")) + plan.loras.get(m.loaded_blocks[model_id], 0)
        if plan.ahead:  # blocks on their way or run last, in buffers of their own (token refiners before the first block)
            in_slots = {slot[1] for slot in m.block_slots.get(model_id, ())}
            passing = {*(entry for entry in m.inflight if entry.startswith(model_id + "/")), *([model_id + "/" + m.loaded_blocks[model_id]] if m.loaded_blocks[model_id] is not None else ())}
            weights += sum(plan.sizes.get(entry.split("/", 1)[1], 0) for entry in passing - in_slots if entry.split("/", 1)[1] not in m.preloaded_blocks_per_model[model_id])
        weights += m.slot_bytes(model_id) + m.state_bytes(model_id)
        weights += sum(residency.nbytes for residency in m.expert_residency.values())
        return max(0, allocator.stats()["allocated"] - weights - self._reclaimable(plan))

    def _reclaimable(self, plan):
        """VRAM held beside this model that the pressure callback gives it when it needs it: what parked offload objects hold
        (memory_pressure.reclaimable), and the preloaded blocks of the models of this object that did not run since its previous cycle
        started (an idle co-tenant, e.g. a vision tower after its encoding). Its measures leave it out, so that its plans may take it; the
        blocks of co-tenants that run between its cycles stay in its measures (they share the VRAM as before rather than evict each other at
        every step)."""
        m, idle = self.manager, 0
        for model_id in m.active_models_ids:
            if model_id != plan.model_id and m.used.get(model_id, 0) < plan.cycles[0] and (model_id in self.plans or model_id in self.fixed):
                idle += sum(size for name, size in m.preloaded_blocks_per_model[model_id].items() if m.block_in_vram(model_id, name))
        return idle + memory_pressure.reclaimable(exclude=m)

    def _end_cycle(self, plan, ended=False):
        if plan.workload is not None:
            key = (*plan.structure, plan.workload)
            state_penalty = self._state_penalty(key)
            if state_penalty is None:
                pass
            elif plan.state_short:
                state_penalty[1] = 0
            elif state_penalty[0]:  # cycles without a shortage of the state: its room may grow back into half of that memory
                state_penalty[1] += 1
                if state_penalty[1] >= PENALTY_PATIENCE:
                    state_penalty[0] = 0 if state_penalty[0] < 2 * PENALTY_MIN else state_penalty[0] // 2
                    state_penalty[1] = 0
            plan.state_short = False
            penalty = self._penalty(key)
            if plan.grew and plan.ahead and (key not in self.measures or self.measures.get((*key, "unmeasured"))):
                self.measures[(*key, "seen")] = max(self.measures.get((*key, "seen"), 0), self._activations(plan))  # state changed: only a lower bound
            if not plan.grew and not plan.short:  # a cycle that ran short peaked with the blocks it released still counted (the penalty has it)
                measure = self._activations(plan, ended) if plan.ahead else allocator.mark_peak() - plan.min_weights - self._reclaimable(plan) - (plan.held if HELD_APART else 0)
                self.measures[key] = max(self.measures.get(key, 0), measure)
                self.measures.pop((*key, "seen"), None)
                if self.measures.pop((*key, "unmeasured"), False) and FIRST_MEASURE_CLEARS_PENALTY:
                    # the shortages before it came from plans that left no room for the activations, which this measure now leaves: their
                    # penalty would count them twice (e.g. a 27B LLM decoding at 11 GiB kept 53 instead of 60 of its 64 blocks)
                    penalty[0], penalty[1], penalty[3] = 0, 0, False
            recovered = plan.recoveries is not None and allocator.stats()["recoveries"] > plan.recoveries
            if recovered:
                # the allocator found the VRAM short and waited for other streams or synchronized the device to reuse memory, which stalls the
                # transfers (H3 at 720p under 11 GB: 14 instead of 12.6 s per step): the next plans leave a block more free
                penalty[0] += plan.largest
            if recovered or plan.short:
                if penalty[3]:  # the last decrease was too much: wait twice as long before the next one
                    penalty[2] = min(2 * penalty[2], PENALTY_PATIENCE_MAX)
                penalty[1], penalty[3] = 0, False
            elif penalty[0]:
                penalty[1] += 1
                if penalty[1] >= penalty[2]:  # enough cycles without shortage: the plans may grow back into half of that memory
                    penalty[0] = 0 if penalty[0] < 2 * PENALTY_MIN else penalty[0] // 2
                    penalty[1], penalty[3] = 0, True
        plan.workload, plan.short = None, False

    def _free_slots(self, plan):
        """No block of the plan is streamed any more: the VRAM slots of the model are freed, with the block loaded in one of them (a block
        loaded while it runs, loaded again into a buffer of its own: the slots are sized again for the blocks streamed when there are). They
        would otherwise hold VRAM, measured as activations. A slot still used by a block in flight is freed at the next cycle."""
        m, model_id = self.manager, plan.model_id
        slots = m.block_slots.get(model_id)
        if not slots:
            return
        m.transfer_stream.wait_stream(torch.cuda.current_stream())  # their memory may still be read by the work queued
        loaded = m.loaded_blocks[model_id]
        if loaded is not None and any(slot[1] == model_id + "/" + loaded for slot in slots):
            m.gpu_unload_blocks(model_id, loaded)
        freed = False
        for slot_no, slot in enumerate(slots):
            if slot[1] is None and slot[0] is not None:
                slot[0], freed = None, True
                m.slot_views = {key: views for key, views in m.slot_views.items() if key[1] != slot_no or not key[0].startswith(model_id + "/")}
        if freed:  # slots in the pool of the weights kept for CUDA graphs give their VRAM back
            m.trim_graph_pool(model_id)
        if all(slot[1] is None for slot in slots):
            del m.block_slots[model_id]

    def _set(self, plan, names):
        """Records the blocks preloaded and links the others (no VRAM change)."""
        m = self.manager
        m.preloaded_blocks_per_model[plan.model_id] = {name: plan.sizes[name] for name in names}
        m.planned_windows[plan.model_id] = plan.window
        m.prefetch_windows.pop(plan.model_id, None)
        m.shuttle_sizes[plan.model_id] = plan.largest
        self._link(plan)

    def _wrap(self, plan, tail=None):
        # The first block transferred on the next pass may be outside the tower. Do
        # not speculate across that boundary until it has actually been crossed.
        m, prefix = self.manager, plan.model_id + "/"
        kept = m.preloaded_blocks_per_model[plan.model_id]
        if plan.before_tower.issubset(kept):
            return
        if tail is None:  # first pass after loading, even when the preload did not change
            tail = next((prefix + name for name, _ in reversed(plan.towers[0][1]) if name not in kept), None)
            if tail is None:
                return
        # Rebuild from observed transfers. Links to newly resident blocks were cut
        # and a reload may have reset the whole chain. Never fetch a resident block.
        from .offload import _learned_successor
        entry = tail
        for _ in range(len(plan.before_tower) + 1):  # bound cycles in the learned links
            entry = _learned_successor(m.link_history.get(entry, ()))
            if entry is None or not entry.startswith(prefix):
                break
            name = entry[len(prefix):]
            if name not in plan.before_tower:
                break
            if name not in kept:
                m.next_blocks_names[tail] = entry
                return
        m.next_blocks_names[tail] = None

    def _link(self, plan):
        """Link the streamed blocks in execution order. Only a recurrent single tower wraps to the next pass."""
        m, model_id = self.manager, plan.model_id
        preloaded = m.preloaded_blocks_per_model[model_id]
        for entry, target in m.next_blocks_names.items():
            # a link learned while the block was streamed (e.g. from a block outside the towers that runs before it) would transfer it again
            # once it is preloaded: its parameters would then point to a buffer still being copied while it runs without waiting for it
            if target is not None and target.startswith(model_id + "/") and target[len(model_id) + 1:] in preloaded:
                m.next_blocks_names[entry] = None
        for name, _ in plan.others:  # out of the chain while preloaded; streamed again, their links are learned as they run
            if name in preloaded:
                entry = model_id + "/" + name
                m.learned_links.discard(entry)
                m.next_blocks_names[entry] = m.prev_blocks_names[entry] = None
        for _, floors in plan.towers:
            first = prev = None
            for name, _ in floors:
                entry = model_id + "/" + name
                m.learned_links.discard(entry)
                if name in preloaded:
                    m.next_blocks_names[entry] = m.prev_blocks_names[entry] = None
                    continue
                if prev is None:
                    first = entry
                else:
                    m.next_blocks_names[prev] = entry
                m.prev_blocks_names[entry] = prev
                prev = entry
            if prev is not None:
                m.next_blocks_names[prev] = None
                if len(plan.towers) == 1 and not self._encoder(model_id):
                    m.next_blocks_names[prev] = first
                    m.prev_blocks_names[first] = prev
                    m.learned_links.add(prev)
                    if plan.before_tower:
                        self._wrap(plan, prev)

    def _complete_loras(self, model_id, entry):
        """A streamed block got the LoRA copies of the adapters active at this step: a preloaded block needs those of every step."""
        m = self.manager
        model = m.models[model_id]
        adapters, data = getattr(model, "_loras_active_adapters", None), getattr(model, "_loras_model_data", None)
        if adapters and data is not None:
            modules = {parent: data[parent] for parent, _, _, _, _ in m.blocks_of_modules[entry] if parent in data}
            if modules:
                m._move_loras(adapters, modules, True, model, mapped=m._mapped(model_id, entry))

    def _drop(self, plan, names):
        """Preloaded blocks leave the VRAM at the start of a cycle and are streamed again (none: the blocks the pressure callback released
        are chained again)."""
        m, model_id = self.manager, plan.model_id
        preloaded = m.preloaded_blocks_per_model[model_id]
        self.dropping = True
        try:
            if model_id in m.active_models_ids:
                if m.ring is not None:  # the staging ring follows the chain of the streamed blocks: emptied before the chain changes
                    m.wait_prefetch()
                    torch.cuda.synchronize()
                    m.ring.reset()
                    for entry in [entry for entry in m.inflight if entry.startswith(model_id + "/")]:
                        m.gpu_unload_blocks(model_id, entry[len(model_id) + 1:])
                else:
                    m.transfer_stream.wait_stream(torch.cuda.current_stream())  # their memory may still be read by the work queued
                for name in names:
                    m.gpu_unload_blocks(model_id, name)
            for name in names:
                del preloaded[name]
            self._link(plan)
            plan.relink = False
        finally:
            self.dropping = False
