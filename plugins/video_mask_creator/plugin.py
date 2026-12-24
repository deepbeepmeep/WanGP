import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from preprocessing.matanyone import app as matanyone_app

PRELOAD_MODELS_ON_TAB_SELECT = False


class MaskGeneratorPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Mask Generator"
        self.version = "1.2.0"
        self._is_active = False
        
        self.matanyone_app = matanyone_app
        self.mask_event_handler = self.matanyone_app.get_mask_generator_event_handler()

    def setup_ui(self):
        self.request_global("server_config")
        self.request_global("get_current_model_settings")
        
        self.request_component("main_tabs")
        self.request_component("state")
        self.request_component("refresh_form_trigger")
        
        self.add_tab(
            tab_id="mask_generator",
            label="Mask Generator",
            component_constructor=self.create_mask_generator_ui,
        )

    def create_mask_generator_ui(self):
        matanyone_tab_state = gr.State({ "tab_no": 0 })
        self.matanyone_app.display(
            tabs=self.main_tabs,
            tab_state=matanyone_tab_state,
            state=self.state,
            refresh_form_trigger=self.refresh_form_trigger,
            server_config=self.server_config,
            get_current_model_settings_fn=self.get_current_model_settings
        )
        self.matanyone_app.PlugIn = self

    def on_tab_select(self, state: dict) -> None:
        if PRELOAD_MODELS_ON_TAB_SELECT:
            self.matanyone_app.ensure_selected_assets(self.server_config)
            self.mask_event_handler(state, True)
        self._is_active = True

    def on_tab_deselect(self, state: dict) -> None:
        if not self._is_active:
            return
        # print("[MaskGeneratorPlugin] Tab deselected. Unloading models...")
        self.mask_event_handler(state, False)
        self._is_active = False
