# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Cooperative cancellation scoped to one worker, including its loading and decode calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from weakref import ref


_check_cancelled = ContextVar("wangp_check_cancelled", default=None)


def weak_callback(method):
    """Let a child call a pipeline method without keeping the pipeline alive."""
    owner, function = ref(method.__self__), method.__func__

    def call(*args, **kwargs):
        instance = owner()
        if instance is not None:
            return function(instance, *args, **kwargs)

    return call


def interrupt_checker(pipeline):
    """Read the live interrupt flag from a child that can outlive its pipeline."""
    owner = ref(pipeline)

    def check():
        instance = owner()
        return instance is not None and instance._interrupt

    return check


def check_cancelled():
    callback = _check_cancelled.get()
    if callback is not None:
        callback()


@contextmanager
def cancellation_context(callback):
    token = _check_cancelled.set(callback)
    try:
        check_cancelled()
        yield
        check_cancelled()
    finally:
        _check_cancelled.reset(token)
