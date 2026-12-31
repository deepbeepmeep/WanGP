# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
class ReconstructionError(ValueError):
    """The input geometry cannot support this reconstruction."""


class NoSurfaceError(ReconstructionError):
    def __init__(self):
        super().__init__("The panorama has no usable surface geometry.")
