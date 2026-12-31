
<p align="center">
  <H2>Memory Management 4.2.0 for the GPU Poor by DeepBeepMeep</H2>	
</p>


mmgp lets large PyTorch models (video, image and audio generators, LLMs) run fast on consumer GPUs, including models larger than the VRAM. It keeps the models in RAM and moves them to the GPU whole or block by block while the GPU computes, quantizes them on the fly or loads prequantized checkpoints, applies LoRAs without merging them, and can replace PyTorch's VRAM allocator to recycle more efficiently the VRAM no longer used. Most of it is plug and play: one call once the models of a pipeline have been created.

It replaces the offloading of the accelerate library, which does not work well with models that are loaded and unloaded several times in a pipeline (for instance a VAE).

Requirements: Python 3.10+, PyTorch 2.1+ (2.3+ for the VRAM allocator), an NVIDIA GPU. The RAM and VRAM needed depend on the models and on the profile: WanGP runs some video models with 6 GB of VRAM.

## Features
- **5 memory profiles** for common amounts of RAM and VRAM, every setting of which can be overridden.
- **Block swapping**: a model larger than its VRAM budget is processed block by block. Blocks are copied to the GPU ahead of their use while the previous ones are computed, in the order learned during the first step (including from one tower of blocks to the next and from one step to the next), into fixed VRAM slots taken from the budget of the model.
- **VRAM preloading**: the part of a budget not needed by the blocks in transit keeps blocks permanently in VRAM, so fewer blocks are transferred at each step.
- **Reserved RAM**: models kept in reserved (pinned) RAM are transferred up to 2 times faster. The reserved RAM is shared between the models by priority; a model that does not fit gets the blocks used at each step first, spread evenly, and models left out go through a small staging ring of reserved RAM, almost as fast as pinned models when the GPU is busy. Pinning copies the weights in parallel into RAM that is then locked in place.
- **Low RAM loading**: a rewritten safetensors library (memory mapped, with read-only zero-copy loading), fast loading of transformers / diffusers models from single files, on the fly 8 bits quantization or prequantized checkpoints.
- **Pluggable quantization formats**: quantization handlers convert other checkpoint formats to quanto when they are loaded, including files that are not safetensors. Scaled FP8 is built in; applications can add their own formats (WanGP adds GGUF, NV FP4, Nunchaku, INT8 ConvRot...).
- **LoRAs applied on the fly**: LoRA, DoRA, LoKr and diff adapters are applied during the forward pass without merging them, which also works with quantized models, with multipliers that may change at each denoising step.
- **MMGP Optimized VRAM Allocator** (Windows and Linux): several GB less peak VRAM with long videos and large images.
- **Co-tenancy**: models used alternately can stay in VRAM together.
- **Progress reporting and cancellation** of loading, quantization and pinning.
- **PyTorch compilation** of the main model.

### Model execution API

Model code can use `from mmgp import runtime, cuda_graphs` without inspecting MMGP's hook attributes:

- `runtime.execution_device(module)` returns the execution device of a managed root or submodule, including while its weights are on CPU. For an unmanaged module it returns its first parameter/buffer's device (CPU for an empty module).
- `runtime.ensure_loaded(module)` requests the owning model's base/preloaded weights before a custom entry point reads them. It keeps the normal co-tenancy and block-swapping policy; it does not make all blocks resident. It does nothing for an unmanaged module.
- `cuda_graphs.run(stage, *args, owner=model, method="forward", enabled=True, **kwargs)` executes an extra graphable stage inside `cuda_graphs.scope()`. A registered stage can omit `owner`. A separate stage can reuse a managed model's weights without changing checkpoint paths or registering those parameters again. Its method follows the same graph contract as a transformer block: weights and explicit inputs only, no CPU synchronization, and tensor outputs/in-place updates only.
- `cuda_graphs.is_enabled(model)` checks graph availability inside the current scope, including registered gates and weight readiness, when preparation is specific to graph execution. `run()` also enforces these conditions.

Extra stages use their owner's existing graph cache, LoRA inputs, weight-placement keys and cleanup. Outside a graph scope, when disabled, or when the owner has no CUDA-graph manager, `run()` calls the selected method normally. PyTorch compilation alone does not enable MMGP CUDA graphs. Module ownership is registered independently of compilation hooks and removed on release; it does not keep models or managers alive. Separately managed roots own themselves; shared descendants use the last configured owner, so pass an explicit root as `owner` when a graph stage uses shared modules.

```python
with cuda_graphs.scope():
    output = cuda_graphs.run(output_stage, hidden, conditioning, owner=transformer)
```

MMGP uses PyTorch's C++ PyTree implementation when available. It flattens nested block arguments and reconstructs outputs during capture and replay. PyTorch's Python implementation remains the fallback. Set `MMGP_GRAPH_CXX_PYTREE=0` before importing MMGP to compare them in separate processes.

### Reusing a CUDA graph across blocks

Set `MMGP_DIAGNOSTICS=1` before starting the process or call `mmgp.diagnostics.enable()`. Run the same generation twice with different seeds. Inspect the **CUDA graph decisions** table in each report. In a Python harness, `diagnostics.graph_summary()` returns the counts and reasons by model and block class. Take the snapshot before `lines, flags = diagnostics.report()` resets the interval.

- **recorded** counts new CUDA recordings. **recaptured** counts recordings for a previously seen call after an eviction or storage change. History covers the most recent 2,048 discarded signatures per manager. New shapes, adapter choices and kernel policies can need their own recordings.
- **copied** counts graphs derived from another layer. **early** counts copies that immediately ran for the new layer, also included in **replayed**. **late** counts copies made after the new layer already ran eagerly. For compatible blocks, use `cuda_graph_replay_key` to replay on the very first call. A cold pass of 30 identical blocks should yield one warmup, one recording, 29 early copies and zero late copies.
- **warmups** counts eager preparations for recording or copying, including the preparations for late copies. **eager** counts explicit fallbacks inside graph dispatch. **unscoped** counts wrapped blocks called outside an enabled graph scope. Inspect all three to detect a fully eager opening pass. **relocated** counts graphs rebound to moved weights. **checked** counts verification runs against eager results.
- Check the reasons below the table for the first differing input or operator, a hook, a seeded operation or a storage lifetime problem. A block class can have several reasons. The first compatible block in each group needs a recording.

### Eager stages beside idle graph memory

With the VMM allocator, offload diagnostics warn when at least 32 MiB of ordinary eager allocations overlap unused chunks of the same model's main graph pool. The report names the source location and distinguishes a fallback from a stage that could try `cuda_graphs.pooled()`. For allocation stacks run with `--vram-debug 16`. Review the saved JSON files without loading a model.

```console
python -m mmgp.allocator.debug idle outputs/vram_debug
python -m mmgp.allocator.debug idle report.json --min-mib 16
```

Overlap is the smaller of the two measurements at a single allocated, reserved or OOM peak. The check excludes allocations still live at report time, suspended pools, weight pools and partially occupied chunks. It can miss stages between peaks. Measure the actual reserved peak after changing the stage.

Use `cuda_graphs.pooled(owner, fn, ...)` inside `cuda_graphs.scope()` for disposable scratch. Keep caches outside it and create escaping outputs under `allocator.normal_allocations()`. On pause, idle scratch needs no copy. MMGP preserves live borrowed graph buffers in RAM. Ordinary eager activations remain in VRAM while their callers hold them.

For a large backup, MMGP can borrow an idle staging ring or reserve a small ring within the pinned RAM budget. Two slots let the caller copy one chunk in RAM while the GPU transfers another. A stream-ordered write to mapped RAM signals completion, with CUDA events as a fallback. The copy runs on the calling thread. Small backups and transfers without room for staging use direct copies.

### Comparing recorded CUDA graphs

Start a fresh process with `MMGP_GRAPH_COMPARE=1` to include **Recorded CUDA graph comparison** in the diagnostic report. Add `MMGP_GRAPH_TEMPLATES=0` for one run so all layers record. Remove both switches for timings. This reads completed CUDA graphs, including custom kernel nodes, without intercepting eager launches. It requires retained recordings and a driver with parameter inspection. The comparison never authorizes reuse.

For each block class and input layout, inspect the first changed dependency, kernel function, launch geometry, memory operation or argument. Node numbers start at one. Argument indices and byte offsets start at zero. Known addresses are represented by role and offset. A matching layout can still contain different scalars. Unrecognized bytes can include padding and private scratch addresses. Ambiguous packed values remain unchanged. Check the actual kernel before deciding which input should change. Samples are bounded to 48 input groups, six layouts per group and 64 layouts per report. The report clears them.

To compare **eager** kernel launches as well, run a separate process with `MMGP_GRAPH_LAUNCH_TRACE=1` and `MMGP_GRAPH_TEMPLATES=0`. The first switch also enables recorded graph comparison. It requires the native trace extension and CUPTI. The probe subscribes during each warmup and leaves an existing profiler alone if the subscription is unavailable. Use a fresh process without either switch for timings.

The **Eager CUDA launches** table groups identical sequences of ordinary and extended kernel launches on the calling thread, including custom kernels. It compares function handles, grid and block dimensions, dynamic shared memory, stream, launch API and attribute count. The last column compares the completed recordings with the first in each group, including normalized kernel arguments. Three identical launches with biases 3, 3 and 7 give a single group with only two matching recordings. Eager observation does not check the values of attributes, scalar arguments, memory operations or work on other threads. These groups help find candidate blocks. They never enable replay. The report holds up to 32 sequences of at most 32,768 launches each.

### Reusing a block recording

There are two optional declarations for a repeated in-place block under the VMM allocator with CUDA graph relocation. Start with `cuda_graph_template_key(self)` for positional calls. MMGP runs the layer eagerly and checks the PyTorch operations and scalars before copying a compatible graph. The key must also cover choices invisible to PyTorch dispatch, including custom kernel arguments.

The optional CPython extension stores dispatch metadata in C++ and compares each operation with the reference as it arrives. A full match reuses the reference. A difference preserves the common prefix so the new recording can become a template. Set `MMGP_GRAPH_NATIVE_TRACE=0` to test the Python implementation, also used when the extension is unavailable. Both use PyTorch dispatch for the warmup and keep the randomness and cuBLAS checks. Rebuild the extension with `python -m mmgp.allocator.build` using CPython 3.10+ and its development headers.

Use `cuda_graph_replay_key` for blocks that can skip their own eager pass. It receives the forward arguments, including keyword arguments. For example, on a block whose only fixed kernel choices are the head count and norm epsilon, and whose cache writes already run outside the graph scope, use

```python
def cuda_graph_replay_key(self, hidden, prefix=None, *, write_cache=False):
    if write_cache or self.training:
        return None
    return (self.heads, self.norm.eps)
```

Equal declarations promise identical operations and scalar parameters for matching calls. By default, return the first input tensor in place and mutate only that tensor. Keep all other inputs explicit. A candidate must need no independent initialization, probes, random operations or Python side effects. MMGP also checks module structure, hooks, weight and adapter layouts, input signatures, static buffers and address relocation. Failed checks fall back to ordinary warmup and capture. Returning `None` declines copying for that call. To force eager execution use a graph gate or `cuda_graphs.register_eager(check)`.

The stronger `cuda_graph_replay_key` declaration also supports the following contracts on the block class.

- Use `cuda_graph_replay_outputs = "inputs"` for a fixed tree of aliases of input tensors with constant metadata. Update the same returned tensors in place each time. Independent tensors need ordinary capture. LTX2 returns two streams with unchanged conditioning fields. Flux2 returns both residuals from a double block.
  These blocks skip operation-trace storage entirely. MMGP checks the declaration, hooks, module structure, precision, layouts, adapters and buffers, collecting addresses for binding during the same walk. A skipped forward cannot reveal a hidden per-layer branch. Check the declaration against eager results before enabling it.
- Use `cuda_graph_stage_parameters = ("norm.weight", "table")` only for small, plain, contiguous, read-only parameters when a kernel packs their pointers with integers and relocation fails. All layers of the class must use the same names in the same order. MMGP stages them like LoRA inputs before every replay. Measure the extra copy.
- If diagnostics report packed integers overlapping an unused activation scale, `cuda_graph_skip_unused_scales = True` on the exact block class declares that only each linear itself accesses its activation scales. MMGP omits the dummy input and output scales of standard weight-only Quanto linears from the relocation map and the list of allowed reads. Linears with activation quantization, hooks or a custom forward implementation keep their scales. Check every relevant path against eager execution before opting in.
- Registered state normally prevents sharing. For a tower like Vidu S3 Avatar, `cuda_graph_replay_state(self)` returns all layer-specific contiguous views of registered state in a fixed order. All other state must be shared at fixed addresses. The optional `cuda_graph_cache_inputs` slice identifies writable cache slots by tensor input ordinal, excluding scalars. Only adopted or registered slots can be rebound. A staged cache input must keep the same static buffer. Rebinding changes the addresses for this layer and preserves normal cache ownership and eviction. Opaque holders stay on ordinary capture. Validate writes and later reads, including streamed placement and resume.

Forward hooks and pre-hooks normally prevent copying. A conditional hook can set `hook.cuda_graph_active` to a cheap, side-effect-free function of no arguments. Only an explicit `False` allows MMGP to ignore that hook for copying. The hook must then have no effect on the graph or its required state. Keep every setting that changes its effect in the graph key. The report names the predicate and shows whether the hook blocked copying. Other hooks on the same module still count.

Declarations are consulted on cache misses. Put changing settings into the call or `cuda_graphs.register_key(provider)`. A backend can register a lazy parameter tensor with `cuda_graphs.register_weight_cache(attribute, prepare)` to recreate a missing cache present in the source graph. For transient **read-only** state rings, `cuda_graph_stage_ring = True` on the block stages the current inputs through shared graph buffers. This costs a copy and keeps the graph independent of the ring's lifetime.

Validate with `MMGP_GRAPH_TEMPLATE_CHECK=32` and `MMGP_GRAPH_RELOCATE_CHECK=32`. The first switch compares up to 32 first-call copies per load against eager results on cloned inputs and raises on a mismatch. The second checks relocated graphs. Disable both for timing. Compare fresh processes with `MMGP_GRAPH_TEMPLATES=0` (ordinary graphs), `MMGP_GRAPH_EARLY_REPLAY=0` (keep the eager comparison) and defaults. Executable sharing via `MMGP_GRAPH_UPDATE` is a separate optimization. A copy can still have its own executable.

The **CUDA graph executables** section and `diagnostics.executable_summary()` count build and transfer events per owner, including direct `cuda_graphs.Graph` users. A rebuild counts as an instantiation. These counts describe the reporting interval. The number of handles currently alive can be different.

For a compatible tower with a block template declaration, MMGP can patch the kernel arguments of one shared executable directly. It scans the unmodified recording once, including weight ranges that initially stayed in place. Each block keeps its current range starts. A move changes that block's binding. Replay applies the binding and launches under the same lock. After the executable is dropped, MMGP instantiates the original recording again and reapplies the binding before launching. The norm and LoRA placement policies are unchanged.

The report lists **Direct block patches** with the number of kernel nodes and pointers. **Patched executable nodes** counts launches using the bindings. The **copied** count includes these logical block entries even when no CUDA graph was cloned. Set `MMGP_GRAPH_PATCH=0` before startup to compare the previous template-copy path with the same sharing policy. Flat recordings can use that path if a direct patch is unavailable. A rejected setter discards the partially patched handle before fallback.

CUDA cannot clone a graph containing a conditional node. The native patcher visits the kernels inside each loop body and patches them on the executable created from that recording. The loop stays on the GPU. An ambiguous packed argument or unsupported node can require a separate recording. The next eligible block can still provide the template for the rest of the tower. If an active loop binding fails or sharing stops, MMGP retires its bindings before launch, runs the current call eagerly, and records subsequent calls separately.

When weights move, MMGP can rebuild a missing lazy tensor registered through `cuda_graphs.register_weight_cache` before it checks the address ranges. The preparation function receives the new parameter and should leave the attribute absent for an unsupported format. MMGP can then use its normal eager fallback.

For multi-pass models, test the actual resolution, frame count and memory profile that enable chunking. Inspect **recorded**, **early**, **relocated**, **recaptured** and **eager** on the first two steps of each pass. A warm replay count alone can hide separate recordings or eager cache creation during initial placement.

Outside direct patching, MMGP handles address changes by patching a copy of the recorded graph. On CUDA 12 or later with retained templates, a block that still owns its executable updates it in place. The same applies when it returns to the original addresses. A block without a handle waits for replay. If CUDA rejects the update, MMGP drops the stale handle and uses the corrected recording at the next replay. The update does not require another capture. If MMGP cannot safely patch the recording itself, the usual capture fallback still applies.

On supported 64-bit Windows and Linux builds, MMGP rewrites kernel, memset and memcpy addresses on a disposable graph copy in C++. The helper builds with `python mmgp/allocator/build.py` and needs no CUDA headers. If it is unavailable, MMGP uses the Python walker. For nested graphs, unrecognized nodes or failed edits it discards the partial copy and retries in Python on a fresh copy. A graph that cannot be safely relocated still takes the ordinary capture path. Set `MMGP_GRAPH_NATIVE_RELOCATE=0` before startup to compare the Python path.

CUDA gives the size of a kernel argument but not the types of its fields, so two integers inside a packed structure can equal the address of a weight. `mmgp/graph_arguments.py` lists the known layouts for both walkers: PyTorch's elementwise, indexing and scatter kernels, whose fast division constants can form such an address, its type conversions, reductions, sorting, `index_select`, `grid_sample` and `torch.cat`, and FlashAttention 2. Their integer and floating-point fields stay unchanged, including the unused ones that PyTorch leaves uninitialized. In any other packed argument, two small integers or a complete set of division constants at a weight's address decline the recording, and the block is captured again. So do the constants of a broadcast operation, such as the scale of `torch.add(x, shift, alpha=0.3)`, and the division constants of cuDNN's convolutions. MMGP knows that these are numbers but not exactly where the compiler or cuDNN placed them. To add a layout, take the argument index, exact size and field offsets from the kernel source and test it on a real capture with both walkers. Leave out any field the source does not prove to be a number: an address left unchanged would point the block at another block's weights. A new entry needs no rebuild of the helper. A new kind of check does.

The executable report counts **Updated in place after relocation** separately from transfers between blocks. The **relocated** count can also include replacement tensors at unchanged addresses, which need no update. Compare with `MMGP_GRAPH_RELOCATE_UPDATE=0` to force the previous rebuild behavior. Use `MMGP_GRAPH_UPDATE=0` to isolate private handles on both sides. Leave the relocation check off when measuring speed.

Recording a block once saves capture work. Keeping one executable for several blocks saves driver memory. For separate graph templates, switching owners uses `cudaGraphExecUpdate`. With direct patches the executable stays attached to its original recording and the CPU sets just the affected kernel arguments for each launch. Node count groups possible matches for CUDA to verify. There is no minimum graph size or duration. MMGP starts by sharing compatible executables. Incompatible updates and stream changes still fall back to separate executables.

MMGP favors sharing when the measurements are inconclusive. A directly patched conditional recording stays shared even if a switch is expensive. CUDA cannot clone it, so splitting the family would require new captures. MMGP skips the switch probe for these recordings unless diagnostics are enabled. A failed patch or a stream change still stops reuse before launch.

On returning bindings, the probe uses CUDA events around nine successful switches on the launch stream. Each switch has a pair of adjacent markers for comparison. The executable report shows the median **stream gap**, median **control** and estimated **exposed** time (median of the paired differences, floored at zero). A long host update can overlap queued GPU work and have little effect on the stream.

For ordinary blocks, **replay** measures the stream interval from the end of the switch through the ensuing launch. MMGP only splits a group if the gap consistently exceeds noise, exceeds 1% of the median replay, and the estimated delay over those samples exceeds the cost of making private handles for the bindings seen. **Estimated private setup** uses the first instantiation time per binding. This avoids creating trial executables or querying driver memory in the launch path. It excludes graph cloning and does not predict the number of future steps. Decoder widths retain their separate switching budget and noise check.

The measurements use existing launches. There is no extra forward pass or wait for the GPU. MMGP checks completion on subsequent switches, then releases the timing events. The decision stays with the group across suspension and weight relocation while the graph entries survive. A group that never switches needs no switch measurements.

For example, two blocks of the same shape can use different weight addresses. Switching a shared handle from A to B and back requires two binding changes even if the transfer buffers stay at fixed addresses. The prefetch worker can transfer weights for B while the GPU runs A. The inference thread enqueues A before setting the shared executable's arguments for B. CPU work overlaps GPU execution as long as launches stay ahead of the device.

A resident decoder can capture all its layers together. `runtime.weights_resident(module)` checks the regular blocks separately from MoE expert banks. When regular blocks stream, the decoder can instead use per-block graphs or spans of consecutive resident blocks. For speculative verification, the width is the number of input rows processed in one pass, including the current token and the proposed tokens. Each width has its own graph cache entry. For widths 5, 5, 3, 5, a first visit to 3 can require a new capture. The last 5 can reuse its original recording. Compatible widths have an additional limit. After the first switch, MMGP budgets 0.2% of accumulated GPU replay time for host updates. A width that switches too often takes a private executable even before the nine samples are collected. Once each width has its own executable, changing widths costs no update.

### Sharing a block load between autoregressive chunks

An autoregressive video model can sometimes run the last denoising pass of chunk A and the first pass of B together. B must have its own initial input and conditioning. At layer i, B may depend on its own previous hidden state and the KV rows A has just produced at that layer. If B needs A's final sample, decoded frames, a sampled token, or any result from a later layer of A to start, finish A first. Check this property in the model before asking MMGP about performance.

Use `runtime.joint_pass_useful(model, tokens, features, predictions=2, tower="blocks")` at each scheduling boundary. Pass the token count of one prediction, the hidden width and the path of the relevant tower. Omit `tower` for a single tower. The decision accounts for the current placement and the estimated compute and transfer times. It does not check the model's dependencies. Never wait for unavailable future inputs to form a pair in a latency-sensitive stream.

The model defines the two steps and their per-layer KV layout. A typical loop is

```python
# Both hidden states are independent. The two calls use the same managed block.
for i, block in enumerate(model.blocks):
    a = step_a.run(block, i, a)  # writes this layer's KV for A
    b = step_b.run(block, i, b)  # reads A's updated rows and keeps its own hidden state
    cache.commit(i)             # model helper for the retained rows, outside capture
    if interrupted():
        return None
```

Here `step_a`, `step_b` and `cache.commit` stand for model code. Call the managed module normally in each step. MMGP reuses the loaded block on consecutive calls and its ordinary prefetch window stays in effect. Keep separate step positions, masks, conditioning and hidden states. Preserve noise order. A state ring created by `runtime.state_ring` with reusable slots can keep this layer's KV on the device for both calls. Once its record exists, use `ring.update(i, rows)` after the last reader if the first call wrote the retained rows in place and the second leaves them intact. This avoids an intervening host copy dependency. Keep the original writeback order if the second call overwrites the rows or the slot is released after each call.

When a secondary tower runs first after loading, declare that order before profiling. For example, `runtime.prefer_towers(model, "video", "audio", "caption", startup="audio")` keeps video first in the weight budget. The first audio block can open a separate preload measurement once per load. Its input size and peak remain distinct from video workloads. The first video block still starts every normal pass. A tuple of secondary names allows alternate entry points. Use this for towers entered through the individual block hooks with first-pass CUDA graphs and optimistic dynamic preload. It does not bypass readiness checks, change manual budgets or force residency. Verify both the opening and subsequent calls in the per-block diagnostics.

For per-block GPU state, use `runtime.state_ring(blocks, name, resident="dynamic")` when `runtime.dynamic_state(blocks)` is true. Automatic preload puts weights and active adapters first. Cache groups share what remains after reserving transfer slots, graph memory, activations and margins. A first pass may keep a complete required bank within its full weight plan. Later passes can promote or spill groups. Read the current views in the handle list returned by `store` each time. Use `resident=True` for CPU-built records or leave residency off for explicit RAM streaming. Always release the ring when finished.

Pass the dynamic ring's actual tensors to the graph. The VMM allocator can hold multiple cache planes in one allocation. MMGP can now bind each contiguous plane directly, including a scale table at a nonzero offset. The ring registers the allocation when parked and invalidates every affected graph before releasing it. Keep plane sizes and order in the replay signature, declare `cuda_graph_cache_inputs` and `cuda_graph_replay_state` for cross-layer copies, and take any additional slices inside the block. The ordinary checks still apply to unrelated views. Use `cuda_graph_stage_ring = True` when temporary slots change too often for direct binding.

For optional state that is cheaper to recompute than to stream, compare the cost of the **entire** bank to `runtime.state_room(blocks)` between passes. This reports measured uncommitted bytes under automatic preload and returns zero while weights stream or the allowance is unknown. Use a dynamic ring even after this check. The hint cannot reserve memory, and other workloads may change the next pass's allowance.

When leaving the last transformer pass for a separate phase that can run without loading a model, call `runtime.finish_pass(transformer)` outside capture before the next phase allocates. For example, a streaming VAE already in VRAM can decode without opening a new preload cycle. Ending the measurement explicitly keeps decoder peaks and allocator stalls out of the transformer's next preload estimate. This leaves its weights in place. Do not call it between layers or inside overlapping stages.

When a second model such as a refiner can run between pairs, `runtime.requires_staging(model, tower="blocks")` reports whether a streamed weight block needs host staging. Omit `tower` to check the whole managed model. Query both models outside graph capture. The answer can change after pinning, eviction or a preload change. It excludes expert banks and state rings. With pageable weights, switching models frequently can interrupt staging. With pinned weights, processing each completed result immediately can reduce time to playback. Validate both orders.

Use the same per-block CUDA graph contract and keep grouping outside the graph. Compare the sequential and paired results, including intermediate KV after wraparound, on every supported cache precision. Measure first and subsequent outputs, allocated and reserved peaks and capture counts on resident, pinned-streaming and pageable-streaming runs. An example is `ViduS3AvatarBackbone.forward_items` in WanGP.

### Windows checkpoint reads

Both automatic modes use parallel buffered reads to fill the Windows file cache for cold, mapped expert batches that the planner expects to reuse. This applies to long passes that can stream experts before routing is known (currently at least 4,096 tokens). Warm batches still use their mappings. Short prompts and single-token decoding keep their existing selective reads. Ordinary blocks already use buffered reads for cold cacheable ranges. This behavior needs no experimental switch.

On Windows, both automatic modes (`MMGP_DIRECT_READS=auto_cache` and `auto_direct`) use sustained read calibration and expert scheduling by default. To compare with the previous mapped scheduler and drive calibration, set `MMGP_STREAM_READS=0` before launching the process.

With dynamic preload, MMGP checks the observed activation footprint before the second block and again as the pass progresses. If the planned blocks stay the same, an expert stream that started before the first block keeps its cache selection. When all ordinary blocks fit, an eligible dense pass can retain whole batches in VRAM as it consumes them from the GPU ring. It spreads these copies across banks that would otherwise read from disk again, leaving room for pending blocks and activations. This uses the VMM allocator and mapped checkpoints. Manual budgets, sparse decoding, custom expert priorities and CUDA graph placements keep their own placement rules.

In both Auto modes a long dense pass can reuse VRAM that VMM still holds from the previous pass. If the transfer ring would be refused, MMGP releases unused allocator memory and checks the available VRAM again. A smaller ring can keep reads running ahead with two regions, one for computation and one for the next transfer. The pass keeps its requested workspace and GPU headroom.

When Windows already holds part of a dense model in RAM, the next cache plan favors keeping those groups. It can replace a cold group with an equally large neighbor if at least half a group's worth of reads can be saved. This keeps the same byte budget and moves each planned group by at most one position.

The calibration uses large reads already made by the model. MMGP records separate measurements for single and parallel readers per volume in `~/.triton/autotune/mmgp_drive_speed.json`. For long mixed expert passes, the default scheduler keeps the two RAM staging slots separate when additional disk slots fit. Two checkpoint workers initially share up to four disk slots. Workers prefer completed uploads. A ready file batch may upload early to an idle GPU region. The consumers still use the batches in order.

In both Auto modes the Windows mapped reader can add up to four 128 MiB disk slots at a time when both readers are idle with more work queued and all destinations occupied. Growth requires two waits of at least 20 ms or one wait of at least 250 ms. For large blocks the queue can now grow to the number of unpinned direct batches in the largest block, up to 64 disk slots in total. Small or unrecognized blocks keep the previous 16-slot ceiling. These are limits. Every new slot must fit the reserved RAM budget and the system RAM floor. The two direct readers and GPU ring size stay the same.

On long mixed passes, a separate worker can warm cold groups in the planned Windows file cache up to one block ahead. It reuses one budgeted 128 MiB buffer even when both RAM transfer slots are busy. It skips groups assigned to direct reads, permanently pinned batches and batches already being staged. If staging catches up with a fill it waits for that read to finish. The normal mapping supplies the weights to the RAM transfer slots. Short passes and autoregressive decoding keep their existing staging. The native row backend sizes its own queue as described below, even with `MMGP_STREAM_READS=0`.

For dense expert streams larger than host RAM, Auto Cache and Auto Direct can reduce the file cache when the drive can feed the GPU in time. This uses a calibrated drive, the standard Windows mapped reader and a single checkpoint volume. Early block samples give a provisional split. Expert blocks refine it. Only groups beyond the furthest started read or cache fill can change source during a pass. At full direct throughput even the small expert scales share the direct request. The drive reads these weights again each step, trading SSD traffic for available RAM. A slower drive or a shorter computation can return the remaining groups to a mixed plan.

### Profile 0 weight placement

With dynamic preload and either Auto Cache or Auto Direct, set the optional model attribute `_mm_residency_preference` before calling `offload.profile`. It accepts three values, case insensitive.

| Value | Behavior |
|---|---|
| `auto` | Default for ordinary transformers. Keep a complete model that fits in VRAM. For a partially resident tower, use ordinary RAM for additional blocks when staging and PCIe transfers can overlap computation. For dense expert streams, also check whether computation can hide the reads left after caching. |
| `vram` | Grow the existing GPU placement as far as the workload permits. This is the default for the VAE and recognized autoregressive decoders, including prompt processing. Blocks that do not fit remain eligible for their usual offload paths. |
| `ram` | Prefer host memory for additional blocks even when a whole tower could fit. The same PCIe, staging and memory checks apply. |

An explicit preload takes priority over these choices. MMGP preserves the whole blocks selected by the model budget, allowing for the base and transfer slots. For example, a 3,000 MB budget with 1,000 MB used by the base and slots selects eight 250 MB blocks. If the measured workload allows fourteen blocks, `vram` can grow to fourteen. With `ram` and sufficient transfer speed and reserved RAM, eight stay in VRAM and the rest stream. VRAM pressure can still release blocks. A manual preload keeps its own placement rules. A zero budget still requests the whole model. Default profile startup estimates alone do not set a minimum.

The PCIe test requires more than 1.5 times the estimated transfer time per block, counting the largest ordinary block and any streamed expert block. For a dense expert stream, `auto` also compares the measured computation time with the time needed to read the largest uncached share of any expert block. When the drive cannot keep up, MMGP gives ordinary blocks as much VRAM as the activations allow. Once all ordinary blocks fit, spare VRAM can keep whole batches of experts that would otherwise come from disk on the next pass. If the file cache holds all the expert weights, drive speed has no bearing on the decision. An explicit `ram` preference keeps the PCIe and host memory checks and skips this drive comparison.

At startup MMGP checks completed measurements without synchronizing the GPU. If a second ordinary block timing is pending, the first block's setup time alone cannot switch the tower to RAM. The first expert block may wait on cold checkpoint pages, so MMGP uses the earlier estimate alongside that sample until another expert block runs. The fastest full-size expert block sampled in a pass bounds the time available to hide reads, including in the saved plan. Once automatic placement starts retaining experts, the reader keeps filling the planned cache groups for the next pass. Memory pressure can still release weights. On a short call the ordinary timing policy is bypassed. Staged and compiled execution, CUDA graph placement, elastic expert placement and private expert row caching retain their existing paths.

The shared rules in `mmgp.auto_preload` resolve a model's preference and decide whether the PCIe timing policy may apply. The model supplies its budget and workload information. For example, a language model may group prompt and decoding calls separately with `_auto_preload_workload` and report its KV memory requirement with `_mm_runtime_vram`. The usual VRAM planner still measures each workload. The pinned pool may serve streamed layers of a decoder even when VRAM has priority.

Ordinary RAM and the file cache save repeated reads from disk while the pages remain resident. The staging ring copies these weights into a reusable pinned buffer. MMGP measures warm weight copies separately from file reads, waits for ring space and state copies. On sampled late jobs it checks how much of the wait reached the GPU stream. The pool can pin an interleaved subset of layers to skip the RAM copy when the staging rate has less than 50% headroom or the median exposed delay exceeds 5% of a block. It counts existing pins, pending reservations and expert read buffers. If the reserved RAM cap or system RAM floor limits that subset, the planner keeps additional layers in VRAM where possible. Any further overflow uses the existing file cache and direct read plan. Existing pinned entries remain available until the pool can reclaim them safely.

Decoder declarations can stay on the model. MMGP recognizes the existing LM engine flags (`_lm_engine_mmgp` and `_lm_engine_adaptive_experts`), KV memory hints and opt-in pinned pool signal. A decoder retains its normal VRAM growth and CPU compute policy. Its expert routing and the ordinary layer timing policy do not compete for placement.

MMGP samples the opening blocks and then every eighth block with CUDA events. It reuses completed events, checks readiness without synchronizing, and samples the first expert group to limit the effect of later read stalls on the estimate. PCIe measurements use real block transfers. Successful passes store estimates in `~/.triton/autotune/mmgp_stream_plans.json`, with at most 128 entries retained for 30 days. The keys include the model and block layout, input tensor shapes and precision, GPU, runtime settings and Auto mode. Ordinary tower keys include the preference and protected blocks. Expert keys also include checkpoint files and drive calibration details. A match guides the first block and queue growth. MMGP checks current budget limits and continues measuring throughout the pass.

Later passes reuse the extra slots. If RAM runs short between passes, MMGP first releases mapped backing pages of GPU copies. For dense mapped experts it can then give up evenly spaced cache groups to cover the queue's growth, rounded to whole groups. It returns extra slots if RAM is still short and releases them all on model unload.

The default loader uses read-only file mappings. On Windows x64, set `MMGP_MMAP_BACKEND=cpp` before starting the process to try the optional native backend. It reads eligible safetensors files into read-only private RAM using unbuffered I/O. The first request for a tensor loads the file's views together. With `streaming=True` it loads just the requested tensor. Live consumers can share the same view. The last tensor or slice releases its storage.

`MMGP_MMAP_CACHE_MB` limits live private views in MiB. The default is one eighth of physical memory, capped at 8192 MiB for ordinary files. These pages use system commit and can be paged out under pressure. The loader leaves room for MMGP's RAM floor and outstanding reservations. If a file exceeds the remaining budget, the ordinary loader keeps its lazy mappings. Eligible direct reads into staging can still use the native reader. Set the limit to zero to test just that reader. Writable tensors, direct reads set to `off`, or a missing native library use the standard loader.

With the C++ backend in either Auto mode, `offload.load_sd(..., expert_rows=...)` can declare stacked expert fields for a dense GPU pass. MAGI-2 Full uses this for its MoE shards. The loader keeps offsets for large expert matrices, reads ordinary weights into private memory and can use the full one-eighth allowance for those views. Each file is admitted as a whole. A failed admission falls back to the normal mapping. Check the checkpoint layout before declaring fields, since only row splitting and per-expert access are lazy.

The residency planner separately budgets reusable expert batches across the pass. It can hold these in ordinary private RAM up to the available commit budget, and use buffered reads into staging for the rest of the hot groups when Windows can keep them in the file cache. When possible, it puts that overflow on fully cached files spread across the pass. This keeps buffered reads away from the files with repeated unbuffered reads. Cold batches use unbuffered file offsets directly into sector-padded slots. The ordinary RAM copies are released on unload. The native backend uses its own file handles and does not require the experimental calibration switch.

On long runs of cached groups, the native planner can trade up to 1/32 of the planned cache for a longer disk queue. Two readers can fill up to 24 disk slots of 128 MiB apiece, still subject to the reserved RAM limit, physical RAM floor and available commit. MMGP charges the extra slots before selecting the groups to keep. A fully cached pass needs no disk queue.

Rebuild the library with `python -m mmgp.checkpoint_cache` using Visual Studio Build Tools with the C++ x64 workload and Windows SDK. Unset `MMGP_MMAP_BACKEND` and restart to restore the default.

### What's new in 4.0
- MMGP Optimized VRAM Allocator (*mmgp.allocator*).
- Faster block swapping with the same VRAM: prefetch window (*prefetchWindow*, set automatically), learned block order across towers and steps, fixed VRAM slots for swapped blocks.
- Staging ring of reserved RAM for the models that are not pinned (*smartPinning*), and a shared reserved RAM plan: blocks used at each step first, spread evenly when they do not all fit, then the blocks preloaded in VRAM, then the rest.
- VRAM preloading and reserved RAM chosen together, and faster pinning (parallel copies into RAM locked in place).
- LoRA and diff adapters whose multiplier is 0 at the current step are skipped and not transferred.
- Fixes: budgets in percent acted as unlimited budgets (80% was read as 80 times the VRAM), and a budget given as a single number instead of a dictionary was ignored.

## Sample applications that use mmgp
It is recommended to have a look at these applications to see how mmgp was implemented in each of them:
- WanGP: https://github.com/deepbeepmeep/Wan2GP (https://wangp.ai):\
A one-stop app for the best open source generative models: video (Wan 2.1/2.2, MiniMax H3, LTX-2, Hunyuan Video 1/1.5, LongCat, Kandinsky...), image (Flux 1/2, Qwen Image, Z-Image, Krea, HiDream...), audio and speech (Ace Step, Qwen3 TTS, Index TTS, Chatterbox, Stable Audio...). It offers a web interface, a generation queue, LoRAs, many quantized formats (int8, fp8, GGUF, NV FP4, Nunchaku) and Deepy, a low VRAM offline agent that orchestrates generation tasks. WanGP uses every feature of mmgp: some of its video models run with 6 GB of VRAM, also on older NVIDIA GPUs.

Earlier standalone applications:
- Hunyuan3D-2GP: https://github.com/deepbeepmeep/Hunyuan3D-2GP :\
A great image to 3D and text to 3D tool by the Tencent team. Thanks to mmgp it can run with less than 6 GB of VRAM

- HuanyuanVideoGP: https://github.com/deepbeepmeep/HunyuanVideoGP :\
One of the best open source Text to Video generator

- FluxFillGP: https://github.com/deepbeepmeep/FluxFillGP :\
One of the best inpainting / outpainting tools based on Flux that can run with less than 12 GB of VRAM.

- Cosmos1GP: https://github.com/deepbeepmeep/Cosmos1GP :\
This application include two models: a text to world generator and a image / video to world (probably the best open source image to video generator).

- OminiControlGP: https://github.com/deepbeepmeep/OminiControlGP :\
A Flux derived application very powerful that can be used to transfer an object of your choice in a prompted scene. With mmgp you can run it with only 6 GB of VRAM.

- YuE GP: https://github.com/deepbeepmeep/YuEGP :\
A great song generator (instruments + singer's voice) based on prompted Lyrics and a genre description. Thanks to mmgp you can run it with less than 10 GB of VRAM without waiting forever.

## Installation
First you need to install the module in your current project with:
```shell
pip install mmgp
```


## Usage 

It is almost plug and play and just needs to be invoked from the main app just after the model pipeline has been created.
1) First make sure that the pipeline explicitly loads the models in the CPU device, for instance:
```
  pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cpu")
```

2) Then add the following lines for a quick setup:
```
  from mmgp import offload, profile_type
  offloadobj = offload.profile(pipe, profile_type.LowRAM_LowVRAM)
```
Instead of a pipeline you may pass a dictionary of models, for instance *{ "transformer": model, "text_encoder": t5, "vae": vae }* (see *Special cases* below). Models that will receive LoRAs must be declared with the *loras* parameter (see *LoRAs* below).

You can choose between 5 profiles depending on your hardware:
- HighRAM_HighVRAM  (1): profile 2 with automatic VRAM preload. All models kept in reserved RAM; as many blocks as fit beside the workload stay in VRAM, and the rest are streamed.
- HighRAM_LowVRAM  (2): all models kept in reserved RAM, sent to the GPU part by part. Runs models larger than the VRAM, leaves VRAM for long videos or large images and switches models fast, needs a lot of RAM
- LowRAM_HighVRAM  (3): profile 4 with automatic VRAM preload. Only the main model ('transformer') kept in reserved RAM; as many blocks as fit beside the workload stay in VRAM, and the rest are streamed.
- LowRAM_LowVRAM  (4): only the main model ('transformer') kept in reserved RAM, sent to the GPU part by part. The most versatile: runs models larger than the VRAM and leaves VRAM for long videos or large images
- VerylowRAM_LowVRAM  (5): no reserved RAM (only a small staging ring with smartPinning), all models sent to the GPU part by part. For PCs short of RAM and VRAM, slower with short steps such as images

Profile 4 is recommended for most configurations, and profile 2 if you have plenty of RAM. Profiles 1 and 3 enable `autoPreload` implicitly: after measuring a workload, they retain as much of the model as fits, including the whole model when possible. With the MMGP VRAM allocator, optional preload can be reclaimed under memory pressure. Without that allocator, the corresponding profile 2/4 budgets apply. Profile 5, the default of *offload.profile*, uses the least reserved RAM.

Models with an `mmgp.experts.ExpertBank` keep their source expert tensors in pageable CPU memory in every profile. Individual experts can have GPU copies, independently within each layer. Ordinary blocks of the model and its declared co-tenants have priority; experts use only the remaining preload budget and are reclaimed first when VRAM runs short. Profiles 2/4/5 leave experts on the CPU unless an explicit budget has room after the ordinary weights, or `autoPreload` is enabled. Profiles 1/3 choose the expert preload dynamically. Splitting a checkpoint does not require loading all its parts into VRAM: register independent stages in the pipe and use `coTenantsMap` for stages that alternate during generation.

An expert compute backend reads `resident_tensors()` inside the bank's `lease()` and executes the other selected experts on the CPU. MMGP owns the GPU copies; the backend must not move source weights. The provided `mmgp.expert_compute.SwiGLUExperts` backend routes, places and schedules SwiGLU experts; their storage format and kernels come from an `ExpertFormat` that a quantization handler registered with `mmgp.quant_router` declares in its `EXPERT_FORMATS`. A bank takes the format of the checkpoint tensors it loads. Its CPU computation runs as a CUDA host function inside the captured graphs, beside optional GPU kernels for the experts with GPU copies. `MMGP_CPU_EXPERT_THREADS` controls the worker count given to the CPU kernels (default: up to eight). Models can wrap generation in `mmgp.runtime.execution_scope(checkpoint)` to make large expert preloads cancellable through their local abort check.

By default the model named 'transformer' is quantized to 8 bits with every profile; set *quantizeTransformer = False* if you do not want it. Profiles 3, 4 and 5 also quantize the text encoders named 'text_encoder' or 'text_encoder_2' when they are T5, Llama or other LLM models.

Every parameter set by a profile can be overridden with one or several parameters accepted by *offload.all* (see below):
```
  from mmgp import offload, profile_type
  offload.profile(pipe, profile_type.LowRAM_LowVRAM, budgets = { "transformer": 6000, "*": 3000 })
```
To see the parameters set by a profile, add *verboseLevel = 2*.

For slow generations, include the lines beginning with `[MMGP Plan]` from WanGP's `--verbose 2` log. They identify the GPU, available VRAM and RAM at load time, the reserved RAM limit, the allocator, the read mode and the block placement. Each block counts once even if a copy remains in RAM. The file cache is a target. Windows can reclaim those pages, and a planned reread can still find data in RAM.

Long expert passes report the first two passes and subsequent changes. Streamed sizes describe the routes used during that pass. The VRAM count at the end includes experts retained from those transfers. The GPU ring holds temporary expert batches separately. Where available, reader speed measures bytes staged per busy second of the independent readers, including any wait for a staging slot. It is not a physical disk counter. The VMM peak is the allocator peak since its last reset. Spill is the amount still allocated in host memory when the stream closes.

**It is highly recommended to put *from mmgp import offload, profile_type* at the top of your main python file (that is as the first import) so that the calls to safetensors (including those of transformers and accelerate) are redirected to mmgp, which needs less RAM.**

*offload.profile* and *offload.all* return an offload object:
- *release()*: unloads the models from the VRAM, releases their reserved RAM and unloads their LoRAs. Call it before setting up other models.
- *unload_all(keep = (), collect = True)* unloads every model from VRAM except those whose ids are in *keep*. To unload one model while keeping its co-tenants, use `mmgp.runtime.unload(module)`. Both calls accept `collect=False` for frequent handoffs where no GPU tensors are held in reference cycles. This defers the explicit Python cycle scan while preserving device synchronization, weight release and allocator cleanup.


## Alternatively you may want to create your own profile with specific parameters:

For example:
```
  from mmgp import offload
  offload.all(pipe, pinnedMemory = True, extraModelsToQuantize = ["text_encoder_2"] )
```  
- pinnedMemory: True (every model), False, or a model id or list of model ids to keep in reserved RAM. Every model pinned to reserved RAM is transferred up to 2 times faster to the GPU, but this requires more RAM.
- partialPinning: pin only the main blocks of the pinned models (their towers of repeated blocks), not their other parameters.
- pinnedPEFTLora: also pin the LoRA weights stored in PEFT modules of the models (False by default).
- perc_reserved_mem_max: maximum share of the RAM that may be reserved, as a fraction (for instance 0.4). 0 by default: the *perc_reserved_mem_max* environment variable, else 40% on Windows and 60% on Linux.
- smartPinning: None by default. Minimum pinning of the models processed block by block that *pinnedMemory* does not pin. With *asyncTransfers*, 0 copies their blocks ahead, with a background thread, into a small staging ring of reserved RAM (three of the largest such blocks), from which they are transferred to the GPU like pinned blocks while the previous blocks are computed, with the same VRAM; a number n > 0 also pins 1 block in n of these models, spread evenly. When the GPU spends long enough on each block (high resolutions, long videos, large models), blocks copied through the ring are as fast as pinned blocks; when blocks are computed quickly, copying them through RAM becomes the limit.
- quantizeTransformer: True by default. The 'transformer' model of the pipe, usually the video or image generator, is quantized on the fly to 8 bits. If you want to save time on disk and reduce the loading time, you may want to load directly a prequantized model. If you don't want to quantize the generator, set *quantizeTransformer* to *False*.
- extraModelsToQuantize: list of additional model ids of models to quantize on the fly. If the corresponding model is already quantized, this option is ignored.
- quantizationType: quanto type used for on the fly quantization (qint8 by default).
- convertWeightsFloatTo: dtype of the FP32 weights of the models (torch.bfloat16 by default), None keeps them in FP32. A *_convertWeightsFloatTo* attribute on a model overrides it for that model, and the modules or parameters that have a *_lock_dtype* attribute keep their dtype.
- budgets: either a number in mega bytes (for all models, 0 for an unlimited budget), a string that is a percentage of the total VRAM (for instance "80%"), or a dictionary that maps model ids to mega bytes or percentages: the approximate VRAM allocated to a model. To define the default value in the dictionary, add an entry named "*".\
The smaller this number, the more VRAM is left for image data / longer videos, but the slower, since the parts of the model are transferred between the RAM and the VRAM at each step. A model too big for its budget is broken down into blocks loaded one after the other; the part of the budget that these transfers do not need keeps blocks permanently in VRAM. The speed of a low budget increases (up to 2 times) with reserved RAM and asyncTransfers.
- workingVRAM: either a number in mega bytes, a string that is a percentage of the total VRAM, or a dictionary that maps model ids to mega bytes: a minimum amount of VRAM that should be left for the data processed by the model. This number prevails if it is in conflict with a too high budget defined for the same model.
- vram_safety_coefficient: float between 0 and 1, 0.85 by default: the maximum share of the VRAM that the models may occupy.
- asyncTransfers: True by default. The next blocks of a model are transferred to the GPU while the current block is computed. This may increase speed by 20% (mostly visible on fast modern GPUs).
  For single-pass `text_encoder` and `text_encoder_2` towers, prefetch ends at the last streamed layer. This also applies when dynamic preload keeps the final layers in VRAM. Language models registered as text encoders that opt into token decoding with `_mm_pinned_pool=True` retain circular prefetching.
  With dynamic preload, a recurrent model with a single tower can run conditioning layers before its first block. If those layers still stream, MMGP waits to observe the first transition between passes before prefetching across it. When the residency plan changes, it uses the learned order and skips layers already in VRAM. A model that knows its branch order can still set it with `runtime.next_block(block, following)`. Check the **wasted load** entries in offload diagnostics for unexpected branches.
- prefetchWindow: None by default: 2 for the models whose budget also preloads blocks in VRAM, 1 for the others. With asyncTransfers, number of blocks transferred ahead of the block being computed, for the models that are pinned or copied through the staging ring. The GPU itself orders these transfers after the computation of the blocks whose memory they reuse, so the next transfers are prepared during the computation; the blocks in transit (window + 1) are taken from the budget of the model, so a window of 2 costs no VRAM beyond it. Windows beyond 1 are only used if their extra blocks fit in 5% of the VRAM. 0 waits for the GPU after every block.
- autoPreload: False by default. With the MMGP Optimized VRAM Allocator (`mmgp.allocator.install()`), the models processed block by block keep in VRAM as much of their blocks as each workload (a denoising stage, a resolution, a model of the pipe) leaves free, instead of the preload of their budget: the first step of a new workload measures what it needs, the next ones fill the VRAM left, and part of the model leaves the VRAM if it runs short, instead of an out of memory error. *True* keeps what was measured for the process; a dictionary keeps it in it, so that an application can tie it to a model definition. Not applied to compiled models or without asynchronous transfers.
- loras: a model id or list of model ids that will receive LoRAs (see *LoRAs*).
- coTenantsMap: a dictionary that maps a model id to a list of other models with which it accepts to share the VRAM at the same time. This is useful to avoid inefficient loading / unloading when two models are used alternately. For instance with *coTenantsMap = { "text_encoder_2": ["text_encoder"] }*, when *text_encoder_2* is loaded it won't unload *text_encoder*. Please note that the reverse is not true as these maps are by design not symmetrical, to allow tailored workflows. If you also need *text_encoder* not to unload *text_encoder_2*: *coTenantsMap = { "text_encoder_2": ["text_encoder"], "text_encoder": ["text_encoder_2"] }*. A small auxiliary model mapped to "*" stays in VRAM with any other model and is never unloaded for one.
- compile: list of model ids to compile, which may accelerate up to x2 depending on the GPU. It makes sense to compile only the model that is used the most, such as the "transformer" model of a video or image generator. Compilation requires Triton, available out of the box on Linux and WSL; on Windows install https://github.com/woct0rdho/triton-windows. *compile_mode* sets the mode of torch.compile ("default"). A submodule with a *_compile_me* attribute set to True or False is compiled or left out whatever its position.
- loading_callback: an *offload.LoadingCallback* to report progress and accept cancellation (see *Loading progress and cancellation*).
- preloadExperts: whether an explicit `budgets` allowance can also preload individual experts after ordinary layers. `offload.all` defaults to True; profiles enable it only when the caller supplies a budget. Dynamic preload handles experts independently of this switch. Source expert weights are never pinned.
- verboseLevel: number between 0 and 2 (1 by default), provides various levels of feedback on the different processes.

If you are short on RAM and plan to work with quantized models, it is recommended to load pre-quantized models directly rather than using on the fly quantization: it is faster and consumes slightly less RAM.

### How the reserved RAM is shared
Within the limit of *perc_reserved_mem_max*, the reserved RAM goes in this order to: the staging ring when blocks of pinned models are left unpinned; the models of *pinnedMemory*, in the order of the pipe: first their blocks computed at each step (spread evenly if they do not all fit, the ring taking the others), then their blocks preloaded in VRAM by their budget, then the rest of these models; then the minimum of *smartPinning*.

### Hints on the models
Attributes that an application may set on its models to tune mmgp:
- *_mmgp_ignore_models* on the pipe: ids of models that mmgp must leave untouched, for instance a component managed by another pipeline.
- *_offload_hooks* on a model or one of its direct submodules: list of methods besides *forward* that require the model in VRAM, for instance *vae._offload_hooks = ["encode", "decode"]*.
- *_convertWeightsFloatTo* on a model and *_lock_dtype* on a module or parameter: see *convertWeightsFloatTo*.
- *_compile_me* on a submodule: see *compile*.
- *_offload_separate_blocks* on a model: paths of submodules that become blocks of their own when the model has a VRAM budget, loaded only while they run, for instance the token embedding and output head of an LLM that a generator uses for its prompt but not while it denoises: *("language_model.model.embed_tokens", "language_model.lm_head")*.


## LoRAs
LoRAs are applied during the forward pass, without merging them in the weights: they work with quantized models, can be changed between generations without reloading the model, and their multipliers can change at each denoising step. Declare the models that will receive them when you set up mmgp, then load the LoRAs at any time:
```
  offloadobj = offload.profile(pipe, profile_type.LowRAM_LowVRAM, loras = "transformer")
  offload.load_loras_into_model(pipe.transformer, ["style.safetensors", "detail.safetensors"], [1.0, [0.8] * 10 + [0.4] * 20])
  offload.set_step_no_for_lora(pipe.transformer, step_no) # at each denoising step, with multipliers that change at each step
```
Supported formats: LoRA (lora_A / lora_B or lora_down / lora_up, with alpha), DoRA, LoKr and diff adapters (full weight or bias differences). The key names must match the module names of the model, if needed after conversion by *preprocess_sd*.
- *load_loras_into_model(model, lora_path, lora_multi = None, activate_all_loras = True, check_only = False, ignore_model_variations = False, pinnedLora = False, maxReservedLoras = -1, split_linear_modules_map = None, preprocess_sd = None)*\
Loads a list of LoRA files with a list of multipliers: a number, or a list of numbers with one value per denoising step. *pinnedLora* keeps the LoRAs in reserved RAM, up to *maxReservedLoras* mega bytes (-1 for no limit). *ignore_model_variations* skips the modules of a LoRA whose shapes do not match the model (a LoRA made for a variant of the model) instead of rejecting it. *split_linear_modules_map* applies LoRAs made for separate linear layers to fused layers and conversely. *check_only* only checks which LoRAs are compatible. The loaded LoRAs are named "0", "1"... in their order in *lora_path*; by default all of them are activated.
- *activate_loras(model, lora_nos, lora_multi = None)*\
Activates the LoRAs whose numbers are in *lora_nos*, with their multipliers. Every LoRA that is not in this list and that was activated previously is deactivated.
- *set_step_no_for_lora(model, step_no)*: selects the multipliers of a denoising step. LoRA and diff adapters whose multiplier is 0 at this step are skipped and, with block swapping, not transferred to the GPU (DoRA and LoKr adapters still apply at 0).
- *unload_loras_from_model(model)*: unloads all the LoRAs of a model.
- *sync_models_loras(model, model2)*: shares the LoRAs of a model with another model of the same architecture (for instance two transformers used one after the other).

### Step schedules with CUDA graphs

Pass the full list of multipliers to `activate_loras` and select the step before calling the model. For a new schedule, call `activate_loras` again. On a graph-enabled model with a device-scale output kernel, MMGP precomputes the FP32 coefficients of ordinary LoRAs and joined LoRAs. Blocks with the same products share a fixed GPU row, updated once per step. A schedule such as `[1.0, 0.75, 0, -0.5]` needs one active and one inactive recording for a fixed input and factor layout across compatible blocks with a replay declaration. Other blocks record individually.

When MMGP packs several LoRAs into a pair of matrices, reuse requires the same effective adapter order, contiguous rank ranges, per-projection scales, factor layout and sharing between projections.

When just one adapter has a nonzero multiplier, MMGP selects matching views of its input and output factors on load and whenever the selection changes. Two packed rank-64 adapters then use 64 rows for each projection. This also applies during eager execution and graph warmup. A resident pack and a streamed pack containing only the selected adapter can reuse the same recording. The selected width follows the adapter's actual rank. BF16 results can differ from older versions that used the whole input matrix. The full pack remains available for steps that use several adapters. Model-managed adapters retain their own selection rules.

On the inactive step of this schedule, MMGP skips the GPU copies of the LoRA factors even if preload has kept them resident. The active recording reads the factors from stable input buffers so that streaming can move the original weights. After suspension MMGP repopulates the coefficient row before the next active replay.

Changing the active adapters, the packing of streamed factors, or the input shape can still select a different recording. Scalar-only kernels, DoRA, LoKr, bias or full differences, and model-managed adapters keep exact multiplier keys. The graph cache and weight relocation follow the same rules as for other block calls.

## Loading and saving models

The module includes several tools to package a light version of your favorite video / image generator:
- *extract_models(obj, prefix)*\
This tool will try to detect for you models that are embedded in a pipeline or in some custom class. It will save you time by building the dictionary of models required by *offload.all* or *offload.profile*. The prefix corresponds to the text that will appear before the name of each model in the dictionary.

- *save_model(model, file_path, do_quantize = False, quantizationType = qint8, config_file_path = None, filter_sd = None, quantize_exclude = None)*\
Saves the tensors of a model already loaded in memory in the safetensors format (much faster to reload). You can save it in a quantized format (default qint8 quantization recommended), except the modules listed in *quantize_exclude*.
The resulting safetensors file contains extra fields in its metadata such as the quantization map and the configuration of the model, so you can move the file around without files such as *config.json* or *file_map.json*.
You will need *load_model_data* or *fast_load_transformers_model* to read the file again. You may also load it using the default *safetensors* library, however you will need to provide in the same directory any complementary file that is usually requested (for instance *config.json*).

- *fast_load_transformers_model(model_path, do_quantize = False, quantizationType = qint8, pinToMemory = False, partialPinning = False, forcedConfigPath = None, defaultConfigPath = None, modelClass = None, writable_tensors = True, default_dtype = torch.bfloat16, ...)*\
Initializes (builds the model hierarchy in memory) and fast loads the corresponding tensors of a 'transformers' or 'diffusers' library model.
The advantages over the original *from_pretrained* method are that a full model can fit into a single file with a filename of your choosing (therefore you can have multiple 'transformers' versions of the same model in the same directory) and that prequantized models are processed in a transparent way. *model_path* may also be a list of files that together form the model. The configuration is read from the metadata of the file, else from *forcedConfigPath* or *defaultConfigPath*; *modelClass* forces the class of the model.
You can also pin to reserved RAM on the fly the whole model or its main blocks (*partialPinning = True*) in a more efficient way (faster and requires less RAM) than if you did through *offload.all* or *offload.profile*.

- *load_model_data(model, file_path, do_quantize = False, quantizationType = qint8, pinToMemory = False, partialPinning = False, writable_tensors = True, default_dtype = torch.bfloat16, ...)*\
Loads the tensors of a model already initialized with no data (for instance with *init_empty_weights*). It detects and handles quantized models, saved previously with *save_model* or in a format of a quantization handler. A model can also be quantized on the fly while being loaded.

Options common to both loading functions:
- *writable_tensors = False*: memory maps the file read-only, without copying its tensors, which needs much less RAM. Use it unless the weights are modified in place.
- *default_dtype*: dtype of the weights that are not quantized; None keeps the dtypes of the checkpoint, and *fp32_dtype* then converts only its FP32 weights.
- *do_quantize* with *quantize_exclude*: list of modules that on the fly quantization leaves out.
- *preprocess_sd*: function or dictionary of renaming rules applied to the state dictionary before loading (for instance to convert the key names of another implementation).
- *fused_split_map*: splits fused weights of the checkpoint (for instance qkv) between the separate modules of the model.
- *modules* and *return_shared_modules*: loads in a model extra module files and returns their tensors, so that another model can be loaded with the same tensors instead of a second copy in RAM.
- *ignore_unused_weights*, *ignore_missing_keys* (*load_model_data*): tolerate weights of the file that the model does not use, or parameters of the model that the file does not provide.

- *load_sd(file_path, filters = None, keep_prefixes = False, writable_tensors = True)*: loads a state dictionary, its quantization map and its tied weights, optionally keeping only the keys with the prefixes of *filters*.


The typical workflow will be:
1) temporarily insert the *save_model* function just after a model has been fully loaded to save a copy of the model / quantized model.
2) replace the full initializing / loading logic with *fast_load_transformers_model* (if there is a *from_pretrained* call to a transformers object) or only the tensor loading functions (*torch.load_model_file* and *torch.load_state_dict*) with *load_model_data* after the initializing logic.

### Quantization formats
*mmgp.quant_router* converts checkpoints in other quantized formats to quanto when they are loaded. Scaled FP8 checkpoints (e4m3fn / e5m2 weights with scales) are supported out of the box. An application can add formats:
- *quant_router.register_handler(handler)*: a module (or its import path) that defines *detect()* and *convert_to_quanto()*, and optionally the quanto qtypes and the Linear module that computes with them.
- *quant_router.register_file_extension(extension, handler)*: loads files of another type through a handler (WanGP loads GGUF files this way).

### Loading progress and cancellation
```
  callback = offload.LoadingCallback(abort_requested = lambda: stop_requested, progress = lambda phase, completed, total, model_id: print(phase, completed, total, model_id))
  with offload.loading_context(callback, model_ids = { "ckpts/transformer.safetensors": "transformer" }):
      transformer = offload.fast_load_transformers_model("ckpts/transformer.safetensors")
  offloadobj = offload.profile(pipe, profile_type.LowRAM_LowVRAM, loading_callback = callback)
```
The progress callback receives the current phase (reading, quantizing, pinning...), the progress within it and the model id. When *abort_requested* returns True, loading stops with an *offload.LoadingCancelled* exception, and *offload.profile* / *offload.all* first release what they had set up.


### Interruptible generation

```python
from mmgp import runtime

with runtime.pace_blocks(checkpoint, seconds=1.0):
    output = pipeline.generate(...)
```

WanGP enters this scope for media generation. The callback runs before each managed tower block, after any host wait and before the block loads its weights. It can handle a pause or raise an exception to stop generation. Keep the model's own checks for work outside these blocks.

MMGP times groups of blocks with three reusable CUDA events on the compute stream. Each group targets half the requested duration. While the GPU runs the latest group and prefetches weights, the host waits for the preceding group to finish. A change of model or input row count starts a fresh estimate. Nested calls during CUDA graph recording skip pacing.

The target is approximate. A single block can take longer than the target, and another block may already be queued behind it. Model handoff and any work outside the tower add to the time before another worker can run.

### Preparing a large input for graphed blocks

With the VMM allocator, an eager stage can write the next hidden state directly into the tower's existing graph input. Inside `cuda_graphs.scope()`, call `cuda_graphs.free_buffer(owner, shape, dtype, device)` for the first contiguous argument of that shape and dtype. If it returns `None`, allocate the input normally.

Before the first capture, MMGP can transfer an ordinary large allocation to the graph pool in place. The tensor keeps its address and physical pages. This requires an exclusive range on the current stream, without recorded consumers on other streams, weight ownership or other mappings that still use those pages. The transfer only changes allocator bookkeeping. If a transfer is unsafe or the installed allocator lacks this feature, MMGP follows its usual input copy rules. Later passes can fill the borrowed buffer directly.

Keep the returned tensor alive until the block consumes it. MMGP tracks that reference to prevent a second loan and to save the contents during a pause. For temporary projection work, `cuda_graphs.pooled(owner, fn, *args)` can use idle graph scratch. The function must leave no temporary tensors in caches or other external state.

### Pausing inside a forward pass

WanGP wraps its pause and wait in `cuda_graphs.pause()`. Use this scope on the worker that owns the paused forward. With the VMM allocator and graph caching enabled, it lets a model give back graph memory while the caller still holds a live tensor from the pool.

```python
from mmgp import cuda_graphs

with cuda_graphs.pause():
    manager.unload_all()
    wait_for_resume()
manager.ensure_model_loaded(model_id)
```

Keep the paused model and its tensors idle until the scope exits. MMGP copies each borrowed storage still held by a caller to RAM once, preserving views. Scratch space and unused inputs need no backup. On exit, the live contents return before any eager operation or graph replay can read them. If the pool cannot be remapped, MMGP restores the tensors outside the pool and discards the affected graphs. An ordinary unload outside the scope still protects tensors that the caller may use immediately.

## MMGP Optimized VRAM Allocator
Recycles more efficiently the VRAM no longer used: several GB less peak VRAM with long videos and large images, the same outputs and speed.

```
from mmgp import allocator
allocator.install()   # before anything initializes CUDA, e.g. at the top of the application
```
- *install(mode = "vmm", spill = False)*: replaces PyTorch's CUDA allocator. It must be called before CUDA is initialized, as PyTorch cannot replace an allocator it has started. With *spill = True*, what VRAM has no room for goes to system RAM instead of raising an out of memory error (slower); when RAM is too short to pin it, the CUDA driver allocates it as for PyTorch's allocator (on Windows, in shared GPU memory).
- *stats(device = None)*: allocated, reserved and peak bytes of the allocator. *torch.cuda.memory_allocated / memory_reserved / max_memory_allocated / max_memory_reserved / reset_peak_memory_stats / memory_stats / empty_cache* are redirected to it.

Requirements: Windows (x64) or Linux (x86_64, glibc 2.17+), PyTorch 2.3 or newer, an NVIDIA driver supporting CUDA 11.2+ (no CUDA toolkit needed). The prebuilt libraries are in *mmgp/allocator*; after changing *vmm_alloc.cpp*, rebuild them with `python -m mmgp.allocator.build` (MSVC on Windows, which also rebuilds the Linux library through WSL when available; g++ on Linux).

Differences with PyTorch's allocator: without *spill*, running out of VRAM raises an out of memory error (PyTorch's own *torch.OutOfMemoryError* with PyTorch 2.6 to 2.15) instead of slowly spilling into shared GPU memory, and *torch.cuda.memory_snapshot* is not available.

### Reference cycles and model switches

Enable `MMGP_DIAGNOSTICS=1` before startup or call `mmgp.diagnostics.enable()` before loading. WanGP also exposes `python wgp.py --offload-diagnostics`. At permanent release, MMGP observes the two scheduled collections after unloading weights and after removing hooks. No new collection is scheduled. A warning at 1 MiB or more on either device includes example reference chains, with callback names and source locations when available.

Read **Reference cycles at permanent release** in the Markdown returned by `diagnostics.report(label)` before resetting the interval. From a saved WanGP report directory run `python -m mmgp.allocator.ram_debug cycles <output-directory>`. The report lists both checkpoints even below the warning threshold. An unavailable audit or absent release leaves the check unverified. In a queue follow the target with a different model to make it release.

Each checkpoint counts Python-visible CPU and CUDA tensor storage whose last owner disappeared during the collection. Weak storage handles deduplicate views and exclude a still-live backing store. This is a process-wide observation. The largest sample chains are bounded and can stop before the root. Allocator reservations, native buffers and live caches need their own checks. Heap inspection costs time and temporary RAM, so run performance tests with diagnostics off.

Run this check separately from the RAM census, `MMGP_RAM_DEBUG_SWITCHES=1` and manual collections. Those can collect an unreachable callback while the live pipeline still owns its buffers and hide the release symptom.

On a routine VMM model switch, MMGP releases the outgoing model's resources as usual. Python reference counting can then release tensors immediately. MMGP leaves unreachable cycles to automatic collection or the next explicit cleanup when the system has enough RAM, no allocations have spilled and the current VRAM budget covers planned weights, model state and allocator headroom. It keeps a full collection under pressure, on explicit unload and with other allocators. This estimate cannot predict future activation peaks. The process-wide GC settings stay unchanged.

A model can opt in at an audited stage boundary with `mmgp.runtime.collect_if_needed()` in place of a forced `gc.collect()`. Release temporary references first. Keep device synchronization, cache invalidation and allocator cleanup separate. The check defers a full scan only with VMM, automatic GC enabled, no active exception, available RAM at or above the pinned pool floor, no active spill and VRAM room at or above the allocator headroom. A model switch also accounts for the incoming model's planned bytes. An ordinary stage does not know the next allocation size. Keep unconditional cleanup for known cycles and explicit teardown.

With `MMGP_RAM_DEBUG_SWITCHES=1`, the RAM debugger also records these opt-in calls under `stage_cycles`, including the call site and whether it would have deferred. The audit forces a collection at every such call.

To inspect cycles at a quiet point before another collection, call `mmgp.allocator.ram_debug.collect_cycles(min_mb=1)`. The RAM debugger includes the same data in each census under `objects.cyclic_garbage`. Start the VRAM debugger before allocating the tensors to include allocation sites. Only recorded allocations have sites.

- `cuda_bytes` counts CUDA storage once across tensor views. The size threshold and `top` limit only the detailed list.
- `cuda_expired_bytes` counts storage that lost its last owner during the check. A view in a cycle can point into storage a live tensor still uses. The allocator may retain pages for reuse after storage expires.
- `cuda_largest` shows the largest buffers, reference chains and available allocation sites. The scan covers unreachable objects visible to Python's collector. Use the VRAM debugger separately for live caches and graph pools.

For an audit at model boundaries, set `MMGP_RAM_DEBUG_SWITCHES=1` before starting the RAM debugger. Inspect `unload_cycles` in its JSON report. Each entry identifies the phase, incoming model and whether collection would normally be deferred. Auditing forces collections and changes timing. Leave it off for performance comparisons.

### VRAM debug mode
Which tensors fill the VRAM at its peak, and where in the code they come from: with the allocator installed, *mmgp.allocator.debug* records every allocation above a size threshold with the innermost module running (its path in the models that mmgp loads), a tag and the Python stack, and copies these records at the peak of each phase (one phase per model that mmgp loads to the GPU) and when an allocation fails.
```
from mmgp.allocator import debug
debug.start(min_mb = 16)          # after allocator.install()
...                               # the workload
debug.report("vram.json")         # JSON for an agent, and vram.md, a summary
```
- *x._allocator_tag = "kv cache"* names the allocation of a tensor (views share it), *with debug.tag("decode tile"):* the allocations of a block of code. Without debug mode, both cost nothing and may stay in the code.
- *mark(name)* starts a phase of your own, *name_models({"name": model})* names the modules of models that mmgp does not load, *reset()* starts new peaks (between two generations), *stop()* ends the recording.
- The report lists, for each phase, the tensors alive at its peak grouped by origin (module path, allocation site, tags), with their sizes and ages at the peak and the full stacks; the allocations still alive when it is written (leaks); the totals of each origin (count, bytes, mean lifetime: short-lived large allocations are scratch buffers).
- *python -m mmgp.allocator.debug summary report.json* prints the summary, *diff before.json after.json* compares the peaks of two reports.

A recorded allocation costs about 8 us (its stack is formatted only in the report); generation speed is otherwise unchanged. The origin is asked from inside the allocation, which takes the GIL: a thread holding the GIL while waiting for a lock that the allocating thread holds would deadlock (PyTorch's own memory history has the same constraint).

## Special cases
Sometimes there isn't an explicit pipe object as each submodel is loaded separately in the main app. If this is the case, you may try to use *extract_models* or create a dictionary that manually maps all the models.\
For instance :


- for flux derived models: 
```
pipe = { "text_encoder": clip, "text_encoder_2": t5, "transformer": model, "vae":ae }
```
- for mochi: 
```
pipe = { "text_encoder": self.text_encoder, "transformer": self.dit, "vae":self.decoder }
```


Please note it is recommended to have always one model whose Id is 'transformer' so that you can leverage predefined profiles. The 'transformer' corresponds to the main image / video model which usually needs to be quantized (this is done on the fly by default when loading the model).

Be careful, lots of models use the T5 XXL as a text encoder. However, quite often their corresponding pipeline configurations point at the official Google T5 XXL repository 
where there is a huge 40GB model to download and load. It is cumbersome as it is a 32 bits model and contains the decoder part of T5 that is not used. 
I suggest you use instead one of the 16 bits encoder only versions available around, for instance:
```
text_encoder_2 = T5EncoderModel.from_pretrained("black-forest-labs/FLUX.1-dev", subfolder="text_encoder_2", torch_dtype=torch.float16)
```

Sometimes just providing the pipe won't be sufficient as you will need to change the content of the core model: 
- For instance you may need to disable an existing CPU offload logic that already exists (such as manual calls to move tensors between cuda and the cpu)
- mmgp tries to fake the device as being "cuda" but sometimes some code won't be fooled and it will create tensors in the cpu device and this may cause some issues.

mmgp is part of WanGP and is licensed under the WanGP Community License 2.0 (see LICENSE.txt at the root of the WanGP repository). You may contact me on twitter @deepbeepmeep

Thanks to
---------
- Huggingface / accelerate for the hooking examples
- Huggingface / quanto for their very useful quantizer
- gau-nernst for his Pinnig RAM samples
