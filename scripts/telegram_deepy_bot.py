#!/usr/bin/env python3
# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Run the Telegram-to-Deepy bridge from a WanGP checkout."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.deepy.telegram_bot import main


if __name__ == "__main__":
    raise SystemExit(main())
