# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Errors of the refiner."""

from dataclasses import dataclass
from typing_extensions import override

from models.mundus.dev.errors import ReconstructionError


@dataclass(slots=True)
class InvalidDifixInputError(ReconstructionError):
    """The refiner was given a picture or a size it cannot take."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


@dataclass(slots=True)
class DifixContractError(ReconstructionError):
    """The networks of the refiner are not the ones this code was written for."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason
