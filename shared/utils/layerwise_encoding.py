# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Several prompts in one pass over a text encoder: each layer runs for every prompt, one after the other, before the next layer. The weights
MMGP streams are transferred once whatever the number of prompts, the outputs are the ones of separate passes and only the layer's input
of each prompt is kept. What comes before the first layer (vision towers included) runs first, for every prompt."""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext

import torch

from shared.utils.phase_progress import text_encoding_progress


def run_together(encodings):
    """The results of generators advanced in turn: an encoder of WanGP yields before each of its layers."""
    encodings = list(encodings)
    results, pending = [None] * len(encodings), list(range(len(encodings)))
    while pending:
        for index in tuple(pending):
            try:
                next(encodings[index])
            except StopIteration as end:
                results[index] = end.value
                pending.remove(index)
    return results


class _Reached(Exception):
    pass


@contextmanager
def _replaced(layers, forwards):
    # the layers without their forward (MMGP's loads included) nor their hooks (progress)
    saved = [(layer, layer.__dict__.get("forward"), layer._forward_hooks, layer._forward_pre_hooks) for layer in layers]
    try:
        for layer, forward in zip(layers, forwards):
            layer.forward, layer._forward_hooks, layer._forward_pre_hooks = forward, OrderedDict(), OrderedDict()
        yield
    finally:
        for layer, forward, hooks, pre_hooks in saved:
            layer._forward_hooks, layer._forward_pre_hooks = hooks, pre_hooks
            if forward is None:
                del layer.forward
            else:
                layer.forward = forward


def _tensors(values):
    return [value for value in values if torch.is_tensor(value)]


@contextmanager
def _run_once(vision):
    # a vision tower runs once per distinct input
    forward, results = vision.forward, []

    def once(*args, **kwargs):
        tensors = _tensors((*args, *kwargs.values()))
        for seen, result in results:
            if len(seen) == len(tensors) and all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(seen, tensors)):
                return result
        result = forward(*args, **kwargs)
        results.append((tensors, result))
        return result

    own = "forward" in vision.__dict__
    vision.forward = once
    try:
        yield
    finally:
        if own:
            vision.forward = forward
        else:
            del vision.forward


def encode_together(calls, layers, hidden_states=(-1,), vision=None, layer_context=None, **progress):
    """The results of calls, each a call of one encoder whose forward only chains its layers (the transformers encoders), in one pass over
    them. hidden_states: the indexes of the output's hidden_states that the caller reads (the last one, normed, by default); the others are
    not kept and the layers after the last one needed do not run. vision: the encoder's vision tower, which runs once per distinct input.
    layer_context(number): optional context for a call's real layer computations, e.g. its original sequence lengths.
    progress: arguments of text_encoding_progress."""
    layers = list(layers)
    total = len(layers)
    wanted = {index % (total + 1) for index in hidden_states} - {0}
    last = max(wanted)
    hidden_of = lambda output: output[0] if isinstance(output, tuple) else output
    like = lambda output, hidden: (hidden, *output[1:]) if isinstance(output, tuple) else hidden
    hidden_in = lambda args, kwargs: args[0] if args else kwargs["hidden_states"]
    progress.setdefault("prompt_count", len(calls))
    with _run_once(vision) if vision is not None else nullcontext(), text_encoding_progress(layers[:last], calls=len(calls), **progress):
        inputs = []

        def reached(*args, **kwargs):
            inputs.append((args, kwargs))
            raise _Reached

        for call in calls:
            try:
                with _replaced(layers, [reached] * total):
                    call()
            except _Reached:
                pass
        first = []  # its output gives the format of the others'
        for number, (args, kwargs) in enumerate(inputs):
            with layer_context(number) if layer_context else nullcontext():
                first.append(layers[0](*args, **kwargs))
        inputs.clear()

        def dry(output, rest):
            def forward(*args, **kwargs):
                hidden = hidden_in(args, kwargs)
                rest.append((args[1:], {name: value for name, value in kwargs.items() if name != "hidden_states"}, bool(args)))
                return like(output, hidden)
            return forward

        arguments = [[] for _ in calls]
        for call, output, rest in zip(calls, first, arguments):
            with _replaced(layers, [dry(output, rest)] * total):
                call()
        hidden = [hidden_of(output) for output in first]
        kept = [{1: value} if 1 in wanted else {} for value in hidden]
        for index in range(1, last):
            for number, rest in enumerate(arguments):
                args, kwargs, positional = rest[index]
                value, hidden[number] = hidden[number], None
                with layer_context(number) if layer_context else nullcontext():
                    output = layers[index](value, *args, **kwargs) if positional else layers[index](*args, hidden_states=value, **kwargs)
                hidden[number] = value = hidden_of(output)
                if index + 1 in wanted:
                    kept[number][index + 1] = value
        arguments = hidden = value = output = None

        def replay(number, index):
            def forward(*args, **kwargs):
                return like(first[number], kept[number].get(index + 1, hidden_in(args, kwargs)) if index + 1 in wanted else hidden_in(args, kwargs))
            return forward

        results = []
        for number, call in enumerate(calls):
            with _replaced(layers, [replay(number, index) for index in range(total)]):
                results.append(call())
        return results
