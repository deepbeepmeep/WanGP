# Copyright (c) 2025-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Shared qtypes registry for custom quantization handlers."""


def use_single_term(transformer):
    """Set the preference before memory planning on this transformer's eligible layers only."""
    for module in transformer.modules():
        if getattr(getattr(module, "format", module), "supports_activation_terms", False):
            module._single_term_activations = True
