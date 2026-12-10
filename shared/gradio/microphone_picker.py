# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The live microphone of an audio input, for models that read their audio live (model def `microphone_guide`, as Vidu S3 Avatar).

A "Live Microphone" button under the input lists the microphones of the machine; the chosen one fills the input with a short placeholder
(one second of silence named after it, its address beside it: shared.utils.live_stream.microphone_placeholder). WanGP hands the placeholder
to the model, which reads the microphone live from Generate on (the recording keeps what it heard). The same button stops it."""
import gradio as gr

from shared.gradio.gradio_media_response_patch import allow_listed_media
from shared.utils import live_stream

STOP, CANCEL = "stop", ""


def render(audio_input, visible, update_form):
    """The button and the microphone list, under audio_input."""
    button = gr.Button("Live Microphone", visible=visible, size="sm", min_width=0, scale=0, elem_classes=["wangp-microphone-button"])
    choice = gr.Radio(choices=[], value=None, label="Choose a Live Microphone", show_label=True, visible=False, interactive=True, elem_classes=["wangp-microphone-choice"])
    if not update_form:
        button.click(fn=_list, inputs=[audio_input], outputs=[choice], queue=False, show_progress="hidden")
        choice.input(fn=_choose, inputs=[choice], outputs=[audio_input, choice], queue=False, show_progress="hidden")
    return button, choice


def _list(audio):
    choices = list(live_stream.list_microphones())
    if live_stream.microphone_address(audio) is not None:
        choices.append(("Stop the Live Microphone", STOP))
    elif not choices:
        gr.Info("No microphone was found on this machine")
        return gr.update(visible=False)
    return gr.update(choices=choices + [("Cancel", CANCEL)], value=None, visible=True)


def _choose(address):
    if address == CANCEL:
        return gr.update(), gr.update(value=None, visible=False)
    if address == STOP:
        return None, gr.update(value=None, visible=False)
    path = live_stream.microphone_placeholder(address)
    allow_listed_media([path])
    return path, gr.update(value=None, visible=False)


def get_css():
    from shared.gradio.camera_picker import LIVE_ICON_SVG, _mask
    return f"""
.wangp-microphone-button {{ align-self: flex-start; }}
.wangp-microphone-button::before {{ content: ""; display: inline-block; width: 16px; height: 16px; margin-right: 6px; vertical-align: -3px;
    background-color: currentColor; -webkit-mask: {_mask(LIVE_ICON_SVG)} center / contain no-repeat; mask: {_mask(LIVE_ICON_SVG)} center / contain no-repeat; }}
"""
