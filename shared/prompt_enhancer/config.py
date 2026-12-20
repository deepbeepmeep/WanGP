# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import sys
from typing import Any

from shared.remote_llm.config import ENHANCER_INKLING2_MINI, ENHANCER_QWEN35_4B, ENHANCER_QWEN35_9B, ENHANCER_QWEN38_27B, ENHANCER_QWEN38_9B, ENHANCER_QWEN38_FLASH_NEXT, ENHANCER_QWEN4_35B_A3B


PROMPT_ENHANCER_SPECULATIVE_DECODING_KEY = "prompt_enhancer_speculative_decoding"
PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO = 2
PROMPT_ENHANCER_SPECULATIVE_DECODING_DEFAULT = PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO
PROMPT_ENHANCER_SPECULATIVE_DECODING_IDS = frozenset((ENHANCER_QWEN35_9B, ENHANCER_QWEN38_27B, ENHANCER_QWEN38_9B, ENHANCER_QWEN38_FLASH_NEXT, ENHANCER_INKLING2_MINI, ENHANCER_QWEN4_35B_A3B))
PROMPT_ENHANCER_SPECULATIVE_DECODING_VRAM_GB = {ENHANCER_QWEN35_9B: 12, ENHANCER_QWEN38_27B: 24, ENHANCER_QWEN38_9B: 8, ENHANCER_QWEN38_FLASH_NEXT: 12, ENHANCER_INKLING2_MINI: 12, ENHANCER_QWEN4_35B_A3B: 16}  # Auto when the model's fit in VRAM is unknown (resolve_..., fit)
MTP_AUTO_SLACK = 512 << 20  # Auto: MTP still pays when it leaves this much of the model out of VRAM (with the model in VRAM it decodes about twice as fast)
MTP_AUTO_FOUR_DRAFTS_VRAM_GB = 24  # Auto on Qwen3.8 27B: 4 draft tokens from this size, from MTP_AUTO_FOUR_DRAFTS_BONSAI_VRAM_GB with Bonsai, 2 otherwise
MTP_AUTO_FOUR_DRAFTS_BONSAI_VRAM_GB = 12
MTP_AUTO_LONG_DRAFTS = 7  # an automatic draft count of 4 on Qwen3.8 27B: this many while the recent drafts are accepted (tool calls, summaries, lists), 4 on the rest
BONSAI_QUANTIZATIONS = ("gguf_ptq1", "gguf_ptq1_25")  # Qwen3.8 27B as Bonsai 2 and Bonsai 2.5: ternary PTQ1_0 weights in a Hadamard basis
QWEN38_27B_QUANTIZATIONS = ("gguf", "gguf_q3", "gguf_q2", *BONSAI_QUANTIZATIONS, "gguf_tq1")
MTP_AUTO_LONG_BACKENDS = ("gguf", "gguf_q3", "gguf_q2", *BONSAI_QUANTIZATIONS)  # where the long chain was measured faster
INKLING2_DRAFTS, INKLING2_AUTO_DRAFTS = 7, 3  # Inkling 2's drafter: the drafts of its block, and those an automatic count verifies while the recent ones are not all accepted
MTP_AUTO_NO_OFFLOAD_VRAM_GB = range(13, 17)  # Auto on GPUs of these sizes: MTP only when the whole model stays in VRAM with it. Below, the fit rule: part of the model often streams there anyway
OTHER_PROGRAMS_VRAM_GIB = 1.5  # the VRAM the desktop and the other programs are expected to hold: Configuration's estimates count it, and a load that more than it slows down says so (other_programs_vram_advice)
PROMPT_ENHANCER_SPECULATIVE_DRAFT_COUNTS = (2, 3, 4)
BLOCK_DRAFT_METHODS = ("dspark", "dflash2", "dspine")
SPECULATIVE_METHOD_LABELS = {"auto": "Auto", "disabled": "Disabled", "mtp": "MTP", "dspark": "DSpark", "dflash2": "DFlash2", "dspine": "DSpine"}
SPECULATIVE_MAX_TOKENS = {"mtp": 8, "dspark": 7, "dflash2": 7, "dspine": 7}
SPECULATIVE_DEFAULT_TOKENS = {"dspark": 7, "dflash2": 5, "dspine": 7}  # the block drafters' automatic draft count (MTP's follows the model and the GPU: mtp_auto_drafts)
QWEN4_DFLASH2_AUTO_DRAFTS = 3  # DFlash2's automatic count on Qwen4-35B-A3B (block_draft_auto_drafts)
QWEN4_DFLASH2_LONG_DRAFTS = 7  # with that count: this many while the recent drafts are accepted (block_draft_auto_long_drafts)
# Auto on Qwen4-35B-A3B: DFlash2 above this VRAM, nothing at or below it. Simulated RTX 50xx cards, UD-IQ4_XS experts, decoding, tok/s on code / chat / reasoning
# prompts (greedy; sampled runs rank the same): 24 GB DFlash2 786 / 495 / 929 (the speeds of 32 GB), MTP 588 / 500 / 601, none 331 / 331 / 330; 16 GB 385 / 299 / 443,
# 314 / 303 / 336, 237 / 238 / 252; 12 GB 191 / 191 / 256, 169 / 143 / 191, 159 / 172 / 179; 8 GB 116 / 91 / 127, 98 / 94 / 108, 107 / 119 / 123.
# Again with the CPU's 8-bit experts (Faster CPU Experts, uncensored): 8 GB DFlash2 112 / 97 / 133 with 830 experts in VRAM, none 106 / 119 / 127 with 1,857.
QWEN4_AUTO_NO_DRAFTS_VRAM_GB = 8
SPECULATIVE_AUTO_TOKENS = 0  # the automatic draft count in the settings form; saved as tokens None
PROMPT_ENHANCER_SPECULATIVE_DECODING_CHOICES = [
    ("Auto (MTP)", PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO),
    ("Disabled", 0),
    *[(f"MTP with {count} draft tokens", 1 if count == 2 else count) for count in PROMPT_ENHANCER_SPECULATIVE_DRAFT_COUNTS],
]


def normalize_prompt_enhancer_speculative_decoding(value: Any) -> int | str | dict:
    if isinstance(value, dict):
        return speculative_decoding_config(value.get("method", "auto"), value.get("tokens"))
    if isinstance(value, str):
        text = value.strip().lower()
        if text in BLOCK_DRAFT_METHODS:
            return text
        if text in ("auto", "2"):
            return PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO
        if text in {str(count) for count in PROMPT_ENHANCER_SPECULATIVE_DRAFT_COUNTS if count > 2}:
            return int(text)
        return 1 if text in {"1", "true", "yes", "on"} else 0
    try:
        mode = int(value)
        return mode if mode == PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO or mode in PROMPT_ENHANCER_SPECULATIVE_DRAFT_COUNTS else (1 if bool(value) else 0)
    except (TypeError, ValueError):
        return PROMPT_ENHANCER_SPECULATIVE_DECODING_DEFAULT


def speculative_decoding_config(method, tokens=None):
    """The saved setting. tokens None (or SPECULATIVE_AUTO_TOKENS): the draft count is automatic, chosen when the model loads (resolve_prompt_enhancer_speculative_decoding)."""
    method = str(method).lower()
    if method not in SPECULATIVE_METHOD_LABELS:
        raise ValueError(f"Unknown speculative decoding method: {method}")
    if method in SPECULATIVE_MAX_TOKENS and tokens not in (None, SPECULATIVE_AUTO_TOKENS):
        tokens = int(tokens)
        if not 1 <= tokens <= SPECULATIVE_MAX_TOKENS[method]:
            raise ValueError(f"{SPECULATIVE_METHOD_LABELS[method]} supports 1 to {SPECULATIVE_MAX_TOKENS[method]} draft tokens.")
    else:
        tokens = None
    return {"method": method, "tokens": tokens}


def split_speculative_decoding(value):
    """(method, draft tokens) of a setting; tokens None: no drafts (Auto, Disabled) or an automatic draft count."""
    value = normalize_prompt_enhancer_speculative_decoding(value)
    if isinstance(value, dict):
        return value["method"], value["tokens"]
    if value in BLOCK_DRAFT_METHODS:
        return value, SPECULATIVE_DEFAULT_TOKENS[value]
    if value == 0:
        return "disabled", None
    if value == PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO:
        return "auto", None
    return "mtp", 2 if value == 1 else value


def mtp_auto_drafts(enhancer_enabled, qwen_backend, total_vram_gb) -> int:
    """MTP's automatic draft count: 4 on Loyal 6GB, Qwen3.8 Flash-Next and, from MTP_AUTO_FOUR_DRAFTS_VRAM_GB (MTP_AUTO_FOUR_DRAFTS_BONSAI_VRAM_GB with Bonsai), on Qwen3.8 27B; 2 otherwise.
    Qwen4: each verification row adds about a quarter of a pass (its routed experts and hyper-connections are read again per row) while its third draft is accepted
    about half the time: 2 drafts are the fastest count measured, and keep verification passes in the GGUF kernels' rows that sum as one row does (exact greedy decoding).
    Inkling 2's drafter gives its 7 drafts in one pass whatever the count: 3 are verified, 7 while they are accepted (mtp_auto_long_drafts)."""
    enhancer_no, vram_gb = int(enhancer_enabled or 0), max(0, int(float(total_vram_gb) + 0.5))
    if enhancer_no == ENHANCER_INKLING2_MINI:
        return INKLING2_AUTO_DRAFTS
    if enhancer_no == ENHANCER_QWEN38_27B and qwen_backend == "gguf_tq1":
        return 4  # one 8-row verification tile covers either 2 or 4 drafts
    return 4 if enhancer_no == ENHANCER_QWEN38_FLASH_NEXT or enhancer_no == ENHANCER_QWEN38_27B and vram_gb >= (MTP_AUTO_FOUR_DRAFTS_BONSAI_VRAM_GB if qwen_backend in BONSAI_QUANTIZATIONS else MTP_AUTO_FOUR_DRAFTS_VRAM_GB) else 2


def mtp_auto_long_drafts(enhancer_enabled, qwen_backend, drafts) -> int:
    """The draft tokens of the long chain of an automatic draft count, 0 without one: where it was measured on Deepy's own passes
    (Qwen3.8 27B, RTX 5090: Q4_K_M 7% faster, tool calls 12% and summaries 17%; Q3 2.5%; Bonsai PTQ1 1.6%; prose unchanged)."""
    if int(enhancer_enabled or 0) == ENHANCER_INKLING2_MINI:  # RTX 5090: a chat answer's prose 68-75 -> 85-91 tokens/s with 3 drafts verified unless the recent ones were accepted, code unchanged
        return INKLING2_DRAFTS if int(drafts or 0) == INKLING2_AUTO_DRAFTS else 0
    return MTP_AUTO_LONG_DRAFTS if int(enhancer_enabled or 0) == ENHANCER_QWEN38_27B and qwen_backend in MTP_AUTO_LONG_BACKENDS and int(drafts or 0) == 4 else 0


def speculative_decoding_runtime(value):
    method, tokens = split_speculative_decoding(value)
    return {"auto": 2, "disabled": 0, "mtp": 1}.get(method, method), tokens


def block_drafters_supported() -> bool:
    """DSpark, DFlash2 and DSpine run on Triton and FlashAttention 2 (the LLM engine uses each one wherever it is supported)."""
    from shared.llm_engines.lmgp.vllm_support import resolve_prompt_enhancer_lm_features
    features = resolve_prompt_enhancer_lm_features()
    return features.triton and features.flash


def block_draft_variant(enhancer_enabled) -> str | None:
    """The model's key in block_draft.BLOCK_DRAFT_VARIANTS: Qwen3.8 27B (and its Bonsai checkpoints), Qwen4-35B-A3B; None for the others."""
    return {ENHANCER_QWEN38_27B: "27b", ENHANCER_QWEN4_35B_A3B: "qwen4_35b_a3b"}.get(int(enhancer_enabled or 0))


def block_draft_methods(enhancer_enabled, quantization=None) -> tuple:
    """The parallel drafters a model offers: DSpark, DFlash2 and DSpine on Qwen3.8 27B (not DSpine on Bonsai), DFlash2 on Qwen4-35B-A3B.
    quantization None: those of any of its checkpoints."""
    from .block_draft import BLOCK_DRAFT_VARIANTS
    variant = block_draft_variant(enhancer_enabled)
    if variant == "27b" and quantization is not None and (quantization == "gguf_tq1" or quantization not in QWEN38_27B_QUANTIZATIONS):
        return ()
    return tuple(method for method in BLOCK_DRAFT_VARIANTS.get(variant, ()) if method != "dspine" or quantization not in BONSAI_QUANTIZATIONS)


def block_draft_auto_drafts(enhancer_enabled, method) -> int:
    """A block drafter's automatic draft count. Qwen4 DFlash2: 3 (RTX 5090, greedy, warm, tok/s, code / chat / reasoning: 3 drafts 467 / 330 / 497 with the fused drafter
    kernels; before them 3 drafts 440 / 311 / 477, 4: ~420 / 257 / 506, the count chosen per window from measured passes 416 / 235 / 455; MTP Auto 383 / 313 / 389): each
    verified row costs about a sixth of a one-token pass on this sparse MoE (its rows read other experts), and chat's later drafts are rarely accepted."""
    return QWEN4_DFLASH2_AUTO_DRAFTS if int(enhancer_enabled or 0) == ENHANCER_QWEN4_35B_A3B and method == "dflash2" else SPECULATIVE_DEFAULT_TOKENS[method]


def block_draft_auto_long_drafts(enhancer_enabled, method, drafts) -> int:
    """The draft tokens of the long chain of a block drafter's automatic draft count, 0 without one. Qwen4 DFlash2: its whole block while the recent drafts are accepted
    (code, reasoning, tool calls), its 3 drafts on the rest (RTX 5090, greedy, tok/s with the prompt pass, code / chat / reasoning: 487 / 362 / 549, against 470 / 362 /
    510 with 3 drafts always, 502 / 300 / 555 with 7 always, and 485 / 327 / 538 with each window's count chosen from its drafts' probabilities, whose readback delays the
    verification). Windows of any size give the tokens of plain decoding (shared.qtypes.gguf.decode_window_rows)."""
    return QWEN4_DFLASH2_LONG_DRAFTS if int(enhancer_enabled or 0) == ENHANCER_QWEN4_35B_A3B and method == "dflash2" and int(drafts or 0) == QWEN4_DFLASH2_AUTO_DRAFTS else 0


def own_drafter_label(enhancer_enabled) -> str:
    """The name of a model's own drafter, the setting's "mtp" method: Inkling 2's is its DSpark block drafter, the Qwen models' their MTP layer."""
    return "DSpark" if int(enhancer_enabled or 0) == ENHANCER_INKLING2_MINI else "MTP"


def speculative_decoding_info(enhancer_enabled) -> str:
    """The help line of the Speculative Decoding dropdown for this model."""
    if int(enhancer_enabled or 0) == ENHANCER_INKLING2_MINI:
        return ("Inkling 2 Mini predicts with its own DSpark drafter (about 1 GiB of VRAM with its context cache). Auto loads it unless the GPU has 8 GB or less or the drafter would push too much "
                "of the model out of VRAM. With Number of Tokens on Auto, each prediction takes 0 to 7 draft tokens, from what they bring on your GPU: many on code and tool calls, few or none on long prose.")
    if int(enhancer_enabled or 0) == ENHANCER_QWEN4_35B_A3B:
        return ("Speculative decoding uses extra VRAM. On Qwen4-35B-A3B, Auto uses its DFlash2 drafter (about 1 GiB of VRAM), which is faster than MTP at every VRAM size: 3 draft tokens per "
                "prediction, 7 on predictable text such as code and tool calls. Auto turns speculative decoding off at 8 GB of VRAM or less, where drafts bring no speed.")
    return ("Speculative decoding uses extra VRAM. Auto keeps MTP off at 8 GB or less and, from 13 to 16 GB, enables it only when the whole model fits in VRAM with it. "
            "Loyal 6GB uses 4 draft tokens. Other Qwen3.8 27B versions use 4 from 24 GB (12 GB with Bonsai), 2 below.")


def speculative_decoding_ui_state(enhancer_enabled, quantization, value, tokens=None):
    methods = ["auto", "disabled"]
    if prompt_enhancer_supports_speculative_decoding(enhancer_enabled):
        methods.append("mtp")
    if block_draft_methods(enhancer_enabled, quantization) and block_drafters_supported():
        methods.extend(block_draft_methods(enhancer_enabled, quantization))
    if isinstance(value, str) and value in SPECULATIVE_METHOD_LABELS:
        method, count = value, tokens
    else:
        method, count = split_speculative_decoding(value)
    if method not in methods:
        method = "auto"
    maximum = SPECULATIVE_MAX_TOKENS.get(method, 0)
    if method == "mtp" and int(enhancer_enabled or 0) == ENHANCER_INKLING2_MINI:
        maximum = INKLING2_DRAFTS
    if method in BLOCK_DRAFT_METHODS:
        from .block_draft import block_draft_spec
        maximum = min(maximum, block_draft_spec(method, bonsai=quantization in BONSAI_QUANTIZATIONS, variant=block_draft_variant(enhancer_enabled))["drafts"])
    count = (min(maximum, int(count)) if count else SPECULATIVE_AUTO_TOKENS) if maximum else None  # a method just selected starts on the automatic count
    counts = [("Auto", SPECULATIVE_AUTO_TOKENS), *[(str(item), item) for item in range(1, maximum + 1)]] if maximum else []
    # Additional residency near 32K context, including draft weights/cache/state.
    # These are approximate ranges, not a capacity check (see BONSAI_VRAM.md).
    costs = {
        "auto": "0 to ~1 GiB" if "mtp" in methods else "0 GiB",
        "disabled": "0 GiB",
        "mtp": "~1 GiB" if int(enhancer_enabled or 0) == ENHANCER_INKLING2_MINI else "~0.5–1 GiB",
        "dspark": "~3–4 GiB",
        "dflash2": "~1 GiB" if int(enhancer_enabled or 0) == ENHANCER_QWEN4_35B_A3B else "~2.5 GiB",  # Qwen4's drafter: 0.5 GB of INT8 weights, a 2,048-token window cache
        "dspine": "~3 GiB",
    }
    labels = {**SPECULATIVE_METHOD_LABELS, "mtp": own_drafter_label(enhancer_enabled)}
    return [(f"{labels[item]} [+{costs[item]} VRAM]", item) for item in methods], method, counts, count


def prompt_enhancer_supports_speculative_decoding(enhancer_enabled: Any) -> bool:
    try:
        return int(enhancer_enabled or 0) in PROMPT_ENHANCER_SPECULATIVE_DECODING_IDS
    except (TypeError, ValueError):
        return False


def validate_prompt_enhancer_speculative_decoding(enhancer_enabled: Any, value: Any) -> int | str | dict:
    enabled = normalize_prompt_enhancer_speculative_decoding(value)
    runtime_mode, _ = speculative_decoding_runtime(enabled)
    if runtime_mode in BLOCK_DRAFT_METHODS and runtime_mode not in block_draft_methods(enhancer_enabled):
        raise ValueError("DSpark, DFlash2 and DSpine require Qwen3.8-27B (DSpark and DFlash2 also Bonsai 27B); Qwen4-35B-A3B offers DFlash2.")
    if runtime_mode not in (0, PROMPT_ENHANCER_SPECULATIVE_DECODING_AUTO) and not prompt_enhancer_supports_speculative_decoding(enhancer_enabled):
        if int(enhancer_enabled or 0) == ENHANCER_QWEN35_4B:
            raise ValueError("Speculative decoding is not available with Qwen3.5-4B.")
        raise ValueError("Speculative decoding requires the Qwen3.5-9B, Qwen3.8-9B, Qwen3.8-27B, Qwen3.8 Flash-Next, Qwen4-35B-A3B or Inkling 2 Mini prompt enhancer.")
    return enabled


def resolve_prompt_enhancer_speculative_decoding(enhancer_enabled: Any, value: Any, total_vram_gb: float | None = None, *, qwen_backend: str = "", fit=None) -> tuple[int | str | dict, str]:
    """The speculative decoding a setting runs, and the message explaining an automatic choice: Auto decides whether MTP runs and with how many
    draft tokens; a method with an automatic draft count always runs, with the count Auto would give MTP or the block drafter's own. fit: a function giving (VRAM the model
    needs without MTP, VRAM MTP adds, VRAM available) in bytes, or None if unknown. Auto then takes MTP unless it would push a model that
    fits in VRAM without it out of VRAM: measured on Qwen3.8 27B IQ2_M, MTP decodes 2.1x faster when both fit (15 GiB) and 1.5-1.7x when
    the weights stream either way (an 11 GB RTX 2080 Ti, a VRAM-limited RTX 4090 after a video), but 20% slower when the model fits
    only without it (11 GiB). On GPUs of MTP_AUTO_NO_OFFLOAD_VRAM_GB, it takes MTP only when nothing is offloaded with it. Without fit, a fixed VRAM size per model decides."""
    mode = validate_prompt_enhancer_speculative_decoding(enhancer_enabled, value)
    method, tokens = split_speculative_decoding(mode)
    if qwen_backend == "gguf_tq1" and method in BLOCK_DRAFT_METHODS:
        raise ValueError("Loyal 6GB supports MTP with the Bonsai 2.5 drafter, or Disabled.")
    if method in BLOCK_DRAFT_METHODS and tokens is None:
        return speculative_decoding_config(method, block_draft_auto_drafts(enhancer_enabled, method)), ""
    if method not in ("auto", "mtp") or tokens is not None:
        return mode, ""
    try:
        enhancer_no = int(enhancer_enabled or 0)
    except (TypeError, ValueError):
        enhancer_no = 0
    required_vram_gb = PROMPT_ENHANCER_SPECULATIVE_DECODING_VRAM_GB.get(enhancer_no)
    if required_vram_gb is None:
        return 0, "Speculative Decoding disabled automatically because the selected model does not support it."
    if total_vram_gb is None:
        try:
            from mmgp import runtime

            total_vram_gb = runtime.vram_capacity() / (1024 ** 3)  # a shared-memory GPU's own memory, not the RAM Windows lends it
        except Exception:
            total_vram_gb = 0
    bonsai = enhancer_no == ENHANCER_QWEN38_27B and qwen_backend in BONSAI_QUANTIZATIONS
    detected_vram_gb = max(0, int(float(total_vram_gb) + 0.5))
    if method == "auto" and enhancer_no == ENHANCER_QWEN4_35B_A3B and "dflash2" in block_draft_methods(enhancer_no) and block_drafters_supported():
        # its block drafter, not MTP: faster at every VRAM size measured (QWEN4_AUTO_NO_DRAFTS_VRAM_GB)
        if detected_vram_gb <= QWEN4_AUTO_NO_DRAFTS_VRAM_GB:
            return 0, f"Speculative Decoding disabled automatically for Qwen4-35B-A3B: {detected_vram_gb} GB VRAM detected ({QWEN4_AUTO_NO_DRAFTS_VRAM_GB} GB or less: drafts bring no speed there)."
        drafts = block_draft_auto_drafts(enhancer_no, "dflash2")
        long_drafts = block_draft_auto_long_drafts(enhancer_no, "dflash2", drafts)
        return speculative_decoding_config("dflash2", drafts), (f"Speculative Decoding enabled automatically for Qwen4-35B-A3B (DFlash2, {drafts} draft tokens"
                                                                 f"{f', {long_drafts} on predictable text' if long_drafts else ''}): {detected_vram_gb} GB VRAM detected.")
    model_label = ("Bonsai 2.5 PTQ1" if qwen_backend == "gguf_ptq1_25" else "Bonsai 2.0 PTQ1") if bonsai else {ENHANCER_QWEN35_9B: "Qwen3.5-9B", ENHANCER_QWEN38_9B: "Qwen3.8-9B", ENHANCER_QWEN38_FLASH_NEXT: "Qwen3.8 Flash-Next", ENHANCER_INKLING2_MINI: "Inkling 2 Mini", ENHANCER_QWEN4_35B_A3B: "Qwen4-35B-A3B"}.get(enhancer_no, "Qwen3.8-27B")
    if qwen_backend == "gguf_tq1":
        model_label = "Loyal 6GB"
    drafts = mtp_auto_drafts(enhancer_no, qwen_backend, total_vram_gb)
    long_drafts = mtp_auto_long_drafts(enhancer_no, qwen_backend, drafts)
    drafter = own_drafter_label(enhancer_no)
    enabled = speculative_decoding_config("mtp", drafts)
    if enhancer_no == ENHANCER_INKLING2_MINI:  # the runner's measured count (MeasuredDrafts): long_drafts is the block's size
        draft_tokens = f"0 to {long_drafts} draft tokens per prediction, from the speed measured while it runs"
    else:
        draft_tokens = f"{drafts} draft tokens{f', {long_drafts} on predictable text' if long_drafts else ''}"
    if method == "mtp":
        return enabled, f"{drafter} draft tokens chosen automatically for {model_label}: {draft_tokens}."
    if float(total_vram_gb) <= 8:  # small GPUs: the drafter, its caches and graphs would take room from the model's blocks
        return 0, f"Speculative Decoding disabled automatically for {model_label}: {max(0.0, float(total_vram_gb)):.2f} GiB VRAM detected (8 GiB or less)."
    enabled_for = f"Speculative Decoding enabled automatically for {model_label} ({draft_tokens})"
    sizes = None if fit is None else fit()
    if sizes is None and (bonsai or qwen_backend == "gguf_tq1"):
        if float(total_vram_gb) > 10:
            return enabled, f"{enabled_for}: {float(total_vram_gb):.2f} GiB VRAM detected (more than 10 GiB)."
        return 0, f"Speculative Decoding disabled automatically for {model_label}: {float(total_vram_gb):.2f} GiB VRAM detected (10 GiB or less)."
    if sizes is not None:
        needed, extra, available = sizes
        gib = lambda nbytes: f"{nbytes / 2**30:.1f}"
        if detected_vram_gb in MTP_AUTO_NO_OFFLOAD_VRAM_GB:
            if needed + extra <= available:
                return enabled, f"{enabled_for}: the whole model fits in VRAM with {drafter} (about {gib(needed + extra)} GiB needed, {gib(available)} GiB available)."
            return 0, f"Speculative Decoding disabled automatically for {model_label}: with {drafter} part of the model would stay out of VRAM (about {gib(needed + extra)} GiB needed, {gib(available)} GiB available)."
        if needed + extra - available <= MTP_AUTO_SLACK:
            return enabled, f"{enabled_for}: with {drafter} it needs about {gib(needed + extra)} GiB of VRAM, {gib(available)} GiB available."
        if needed - available <= MTP_AUTO_SLACK:
            return 0, (f"Speculative Decoding disabled automatically for {model_label}: it fits or nearly fits in VRAM without {drafter} (about {gib(needed)} GiB needed, "
                       f"{gib(available)} GiB available), not with it (+{gib(extra)} GiB would stream part of the model at every pass).")
        return enabled, (f"{enabled_for}: part of the model streams from RAM either way (about {gib(needed)} GiB needed, "
                   f"{gib(available)} GiB available), and {drafter} decodes several tokens per pass over it.")
    if detected_vram_gb >= required_vram_gb:
        return enabled, f"{enabled_for}: {detected_vram_gb} GB VRAM detected (minimum {required_vram_gb} GB)."
    return 0, f"Speculative Decoding disabled automatically for {model_label}: {detected_vram_gb} GB VRAM detected (minimum {required_vram_gb} GB)."


def other_programs_vram_advice(enhancer_enabled: Any, value: Any, fit, others: int | None, total_vram_gb: float | None = None, *, qwen_backend: str = "") -> str:
    """What to tell the user when the VRAM the other programs hold costs speed, "" otherwise: with no more than OTHER_PROGRAMS_VRAM_GIB of
    it, Auto would run MTP, or the model would stay whole in VRAM with the speculative decoding of the setting (a block drafter's own VRAM
    is not counted). fit: as for resolve_prompt_enhancer_speculative_decoding; others: the VRAM they hold in bytes, None if unknown."""
    freed = 0 if others is None else others - int(OTHER_PROGRAMS_VRAM_GIB * 2**30)
    sizes = fit() if freed > 0 else None
    if sizes is None:
        return ""
    needed, extra, available = sizes

    def outcome(available):  # (MTP runs, the model stays whole in VRAM) with this much VRAM
        mtp = speculative_decoding_runtime(resolve_prompt_enhancer_speculative_decoding(enhancer_enabled, value, total_vram_gb, qwen_backend=qwen_backend, fit=lambda: (needed, extra, available))[0])[0] == 1
        return mtp, needed + (extra if mtp else 0) <= available
    (mtp, whole), (expected_mtp, expected_whole) = outcome(available), outcome(available + freed)
    if expected_mtp and not mtp:
        gain = "Speculative Decoding would run, and the LLM would answer about twice as fast"
    elif expected_whole and not whole:
        gain = "the whole LLM would stay in VRAM, while part of it now runs from RAM, which is slower"
    else:
        return ""
    tool = "scripts\\gpumem.cmd, in the WanGP folder," if sys.platform == "win32" else "nvidia-smi"
    return (f"Other programs hold {others / 2**30:.1f} GiB of this GPU's VRAM, more than the {OTHER_PROGRAMS_VRAM_GIB:g} GiB expected: without the excess, {gain}. "
            f"Run {tool} to see which programs hold VRAM, and close those you do not need.")
