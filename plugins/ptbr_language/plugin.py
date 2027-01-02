# Copyright (c) 2027 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Adds a language selector (English / Português) to the WanGP page."""
from pathlib import Path

from shared.utils.plugins import WAN2GPPlugin


class LanguagePlugin(WAN2GPPlugin):
    def setup_ui(self):
        folder = Path(__file__).parent
        self.add_custom_js("\n".join((folder / name).read_text(encoding="utf-8") for name in ("pt-BR.js", "pt-BR-ui.js", "i18n.js")))
