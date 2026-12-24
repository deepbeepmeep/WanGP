# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Deepy Jobs screen: what Deepy Prime published, from the chat or from scheduled jobs, and the jobs themselves."""
import gradio as gr

from shared.deepy.publications import WEB_PATH
from shared.utils.plugins import WAN2GPPlugin


class PublicationsPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Deepy Jobs"
        self.version = "1.0.0"
        self.description = "Schedule jobs for Deepy Prime and read the documents it published"

    def setup_ui(self):
        self.request_global("args")
        self.request_global("server_config")
        self.add_tab(tab_id="publications", label="Deepy Jobs", component_constructor=self.create_ui)
        self.register_web_app(WEB_PATH, self.create_web_app)

    def create_web_app(self):
        from .api import create_app
        return create_app(self.server_config, self.args.lock_config)

    def create_ui(self):
        gr.HTML(f"""<div class="wangp-addon-web-view">
  <iframe data-src=".{WEB_PATH}/?embedded=1" title="Deepy Jobs" allow="fullscreen; clipboard-write" style="width:100%;height:calc(100vh - 150px);min-height:560px;border:0"></iframe>
</div>""", padding=False)
