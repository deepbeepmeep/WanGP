# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How far the running task is, for Deepy: its phase, windows and outputs, and a gross estimate of the time left."""
from shared.utils.generation_state import generation_clock


def reset_progress(gen):
    """A task starts: nothing measured on the previous one applies to it."""
    gen["task_timing"] = {}
    gen["phase_end"] = None


def mark_progress(gen, unit):
    """An "output" or a sliding "window" starts: the one before it has just ended, decoding included."""
    now, timing = generation_clock(gen), gen.setdefault("task_timing", {})
    for name in ("window", "output") if unit == "output" else ("window",):
        start = timing.pop(f"{name}_at", None)
        if start is not None:
            timing[f"{name}_s"] = now - start
    timing[f"{unit}_at"] = now


def generation_status(gen, task):
    """Seconds are active ones (pauses excluded). A left_* value is None when nothing measured supports it."""
    now, timing = generation_clock(gen), gen.get("task_timing", {})
    phase, step = gen.get("progress_phase") or ("", -1)
    total, unit = gen.get("phase_progress_units", (0, None))
    window, output = gen.get("window_no", 1), gen.get("repeat_no", 1)
    windows, outputs = gen.get("total_windows", 1) + gen.get("extra_windows", 0), gen.get("total_generation", 1) + gen.get("extra_orders", 0)
    status = {"elapsed_s": round(now - task.get("_api_started_at", now), 1), "phase": phase, "window": window, "windows": max(windows, 1), "output": output,
              "outputs": max(outputs, 1), "waiting": max(len(gen.get("queue", ())) - 1, 0)}
    if step >= 0 and total and total > 0:
        status.update(done=min(step, total), total=total, unit=unit or "steps")
    phase_end = gen.get("phase_end")
    left_phase = None if phase_end is None or phase_end <= now else phase_end - now
    window_s, output_s = timing.get("window_s"), timing.get("output_s")
    left_window = left_task = None
    if window_s is not None and "window_at" in timing:
        left_window = max(left_phase or 0, window_s - (now - timing["window_at"])) or None
        left_task = (left_window or 0) + max(windows - window, 0) * window_s
        left_task += max(outputs - output, 0) * (output_s if output_s is not None else windows * window_s)
    return {**status, "left_phase_s": left_phase, "left_window_s": left_window, "left_task_s": left_task or None}


def duration_text(seconds):
    return "a few seconds" if seconds < 10 else f"{round(seconds / 10) * 10} s" if seconds < 90 else f"{round(seconds / 60)} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def left_text(status):
    task, window = status["left_task_s"], status["left_window_s"]
    if task is None:
        phase = status["left_phase_s"]
        return "Time left unknown." if phase is None else f"About {duration_text(phase)} left in this phase, total unknown."
    if window is None or task <= window:
        return f"Roughly {duration_text(task)} left for the task."
    return f"About {duration_text(window)} left in this {'window' if status['windows'] > 1 else 'output'}, roughly {duration_text(task)} for the task."


def status_text(status):
    where = [f"{name} {status[key]} of {status[key + 's']}" for name, key in (("Output", "output"), ("Window", "window")) if status[key + "s"] > 1]
    if status["phase"]:
        where.append(status["phase"])
    if "total" in status:
        where.append(f"{status['done']} of {status['total']} {status['unit']}")
    waiting = status["waiting"]
    return " ".join(filter(None, (f"Running for {duration_text(status['elapsed_s'])} (pauses excluded).", ", ".join(where) + "." if where else "", left_text(status),
                                  f"{waiting} task{'s' * (waiting > 1)} waiting." if waiting else "")))
