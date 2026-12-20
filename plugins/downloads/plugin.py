import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from shared.utils.file_moves import move_file_if_absent
import os
import tempfile
from pathlib import Path
from datetime import datetime
from huggingface_hub import snapshot_download


class DownloadsPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()

    def setup_ui(self):
        self.request_global("get_lora_dir")
        self.request_global("refresh_lora_list")

        self.request_component("state")
        self.request_component("lset_name")
        self.request_component("loras_choices")

        self.add_tab(
            tab_id="downloads",
            label="Downloads",
            component_constructor=self.create_downloads_ui,
        )

    def create_downloads_ui(self):
        with gr.Row():
            with gr.Row(scale=2):
                gr.Markdown("<I>WanGP's Lora Festival ! Press the following button to download i2v <B>Remade_AI</B> Loras collection (and bonuses Loras).")
            with gr.Row(scale=1):
                self.download_loras_btn = gr.Button("---> Let the Lora's Festival Start !", scale=1)
            with gr.Row(scale=1):
                gr.Markdown("")
        self.download_status = gr.Markdown()
        self.download_loras_btn.click(
            fn=self.download_loras_action, 
            inputs=[], 
            outputs=[self.download_status]
        ).then(
            fn=self.refresh_lora_list, 
            inputs=[self.state, self.lset_name, self.loras_choices], 
            outputs=[self.lset_name, self.loras_choices]
        )

    def download_loras_action(self):
        yield "<B><FONT SIZE=3>Please wait while the Loras are being downloaded</B></FONT>"
        lora_dir = Path(self.get_lora_dir("i2v"))
        log_path = lora_dir / "log.txt"
        if os.path.lexists(log_path):
            yield "<B><FONT SIZE=3>Loras's Festival is already ON ! (Loras already downloaded)</B></FONT>"
            return

        skipped = []
        with tempfile.TemporaryDirectory(prefix=".wangp_loras_", dir=lora_dir) as tmp_path:
            snapshot_download(repo_id="DeepBeepMeep/Wan2.1", allow_patterns="loras_i2v/*", local_dir=tmp_path)
            for source in (Path(tmp_path) / "loras_i2v").iterdir():
                if not source.is_file() or source.name.startswith("."):
                    continue
                target = lora_dir / source.name
                if target == log_path or not move_file_if_absent(source, target):
                    skipped.append(source.name)

            log = f"Loras downloaded on {datetime.now():%Y-%m-%d at %H:%M:%S}"
            if skipped:
                log += "\nSkipped files: " + ", ".join(sorted(skipped))
            staged_log = Path(tmp_path) / "log.txt"
            staged_log.write_text(log, encoding="utf-8")
            move_file_if_absent(staged_log, log_path)

        status = "<B><FONT SIZE=3 COLOR=green>LoRA Festival download complete.</FONT></B>"
        if skipped:
            status += f" Skipped {len(skipped)} existing file{'s' if len(skipped) != 1 else ''}. See log.txt for details."
        yield status
