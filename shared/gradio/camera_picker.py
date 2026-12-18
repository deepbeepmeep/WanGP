# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The live session of a Control Video input, for models that read their Control Video live (model def `camera_guide`).

While the input is empty its upload area is split in two: the usual file upload on the left, "Start a Realtime Session" on the right,
whose click turns on the machine's default (first) camera, or a simulated camera that plays the video the input held when there is none.
The input then shows what the camera films (live preview), with a hybrid button as Gradio's webcam has: Stop Live Camera, which releases
the camera and leaves live mode (the input empty), and a chevron that lists the cameras. Leaving the input's top-level tab turns the camera
off (live_media.js clicks Stop from the tabs' select event), and Gradio's webcam source too. The edit itself is started with Generate, as any. The chosen camera fills the input with a short placeholder video standing for it (its address in the file's
metadata, shared.utils.live_stream.camera_placeholder): WanGP then hands the camera address to the model instead of the video.

The CSS also serves every video input of WanGP: Gradio's webcam source (which records a clip in the browser, a Control Video for any model)
says so, keeps its source buttons visible once the webcam is open, and every button of these inputs shows a tooltip after one second."""
import os
import uuid
from pathlib import Path

import gradio as gr

from shared.gradio.gradio_media_response_patch import allow_listed_media
from shared.utils import live_stream

LIVE_ICON_SVG = ("<svg viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round' xmlns='http://www.w3.org/2000/svg'>"
                 "<circle cx='12' cy='12' r='2.2' fill='black'/><path d='M8.2 8.2a5.4 5.4 0 0 0 0 7.6'/><path d='M15.8 8.2a5.4 5.4 0 0 1 0 7.6'/>"
                 "<path d='M5.2 5.2a9.6 9.6 0 0 0 0 13.6'/><path d='M18.8 5.2a9.6 9.6 0 0 1 0 13.6'/></svg>")
# the top tabs' select event: the cameras of the inputs it hid are turned off (their Stop Live Camera clicked), and Gradio's webcam source of
# the video inputs it hid is closed (back to the upload source, which releases the browser's camera)
# (from the tab buttons: a tab not selected may stay displayed, kept alive off screen as the Media Generator tab is,
# shared.gradio.gradio_queue_focus_patch)
STOP_HIDDEN_CAMERAS_JS = """() => {
    const away = (element) => { for (let tab = element.closest(".tabitem"); tab; tab = tab.parentElement.closest(".tabitem"))
        if (getComputedStyle(tab).display === "none" || document.querySelector(`[role="tab"][aria-controls="${tab.id}"][aria-selected="false"]`)) return true;
        return false; };
    for (const anchor of document.querySelectorAll(".wangp-camera-anchor")) {
        const stop = anchor.querySelector(":scope > .wangp-live-controls:not(.hide):not(.hidden) button.wangp-live-stop");
        if (stop && away(anchor)) stop.click();
    }
    for (const container of document.querySelectorAll(".video-container:has(> .source-selection > button.selected:nth-child(2))")) {
        const video = container.querySelector(":scope > .upload-container video");
        if (video && video.srcObject && away(container)) container.querySelector(":scope > .source-selection > button:nth-child(1)").click();
    }
}"""
CHEVRON_SVG = "<svg viewBox='0 0 24 24' xmlns='http://www.w3.org/2000/svg'><path d='M6 9l6 6 6-6' fill='none' stroke='black' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'/></svg>"


def render(video_input, visible, update_form, main_tabs=None):
    """The realtime half of the empty input, the hybrid Stop / camera button, the camera list and the preview, inside the column that holds
    video_input (positioned over it)."""
    button = gr.Button("Start a Realtime Session", visible=visible, elem_classes=["wangp-live-access"])
    with gr.Row(visible=False, elem_classes=["wangp-live-controls"]) as controls:
        stop = gr.Button("Stop Live Camera", size="sm", min_width=0, scale=0, elem_classes=["wangp-live-stop"])
        chevron = gr.Button("", size="sm", min_width=0, scale=0, elem_classes=["wangp-live-chevron"])
    # the cameras at once (one click chooses), above the input
    choice = gr.Radio(choices=[], value=None, label="Choose a Live Camera", show_label=True, visible=False, interactive=True, elem_classes=["wangp-camera-choice"])
    # what the chosen camera films, over the input's camera card (during an edit: the frames the edit reads)
    preview = gr.HTML("", visible=False, elem_classes=["wangp-camera-preview"])
    source = gr.State(None)  # the video the input held before (the simulated camera plays it)
    if not update_form:
        button.click(fn=_access, inputs=[video_input, source], outputs=[video_input, choice, source], queue=False, show_progress="hidden")
        stop.click(fn=_stop, outputs=[video_input, choice], queue=False, show_progress="hidden")
        chevron.click(fn=_cameras, inputs=[video_input, source], outputs=[choice], queue=False, show_progress="hidden")
        choice.input(fn=_choose, inputs=[choice], outputs=[video_input, choice], queue=False, show_progress="hidden")
        video_input.change(fn=_preview, inputs=[video_input], outputs=[preview, controls], queue=False, show_progress="hidden")
        if main_tabs is not None:
            main_tabs.select(fn=None, js=STOP_HIDDEN_CAMERAS_JS, queue=False, show_progress="hidden")
    return button, choice


def _video_file(video):
    return video if isinstance(video, str) and os.path.isfile(video) and live_stream.camera_address(video) is None else None


def _camera_choices(video, source=None):
    choices = list(live_stream.list_cameras())
    source = _video_file(video) or _video_file(source)
    if source is not None:
        choices.append((f"Simulated Camera: plays {os.path.basename(source)} on a clock", live_stream.CAMERA_PREFIX + live_stream.SIMULATED_CAMERA + source))
    return choices


def _access(video, source):
    """Start a Realtime Session: the default (first) camera of the machine, a simulated camera when there is none."""
    choices = _camera_choices(video, source)
    if not choices:
        gr.Info("No camera was found on this machine")
        return gr.update(), gr.update(visible=False), gr.update()
    path, hidden = _choose(choices[0][1])
    return path, hidden, _video_file(video) or source


def _stop():
    """Stop Live Camera: the camera released (its preview ends with the input's value) and live mode left."""
    return None, gr.update(visible=False)


def _preview(video):
    """The live preview and the hybrid button, while a camera is chosen."""
    address = live_stream.camera_address(video)
    if address is None:
        return gr.update(value="", visible=False), gr.update(visible=False)
    url = live_stream.preview_url(address)
    if url is None:  # a simulated camera: its card, and the live controls
        return gr.update(value="", visible=False), gr.update(visible=True)
    # a blank picture whose load starts the preview's WebSocket (live_media.js); a new element each time: the preview restarts
    blank = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    return gr.update(value=f'<img src="{blank}" data-wangp-ws="{url}" data-v="{uuid.uuid4().hex[:8]}" alt="Live camera">', visible=True), gr.update(visible=True)


def get_javascript():
    return (Path(__file__).with_name("live_media.js")).read_text(encoding="utf-8")


def _cameras(video, source=None):
    choices = _camera_choices(video, source)
    if not choices:
        gr.Info("No camera was found on this machine")
        return gr.update(visible=False)
    return gr.update(choices=choices + [("Cancel", "")], value=None, visible=True)


def _choose(address):
    if not address:
        return gr.update(), gr.update(visible=False)
    path = live_stream.camera_placeholder(address)
    allow_listed_media([path])
    return path, gr.update(value=None, visible=False)


def _mask(svg):
    return 'url("data:image/svg+xml,' + svg.replace("<", "%3C").replace(">", "%3E").replace("#", "%23") + '")'


def _tooltip(selector, text=None):
    """A tooltip above the buttons of selector after one second of hover: text, else their aria-label."""
    content = f'"{text}"' if text is not None else "attr(aria-label)"
    return (f"{selector} {{ position: relative; }}\n"
            f"{selector}::after {{ content: {content}; position: absolute; bottom: calc(100% + 6px); left: 50%; transform: translateX(-50%); z-index: 60;"
            " white-space: nowrap; padding: 3px 8px; border-radius: 4px; background: var(--neutral-800); color: white; font-size: 12px; font-weight: normal;"
            " line-height: 1.3; pointer-events: none; opacity: 0; transition: opacity 0.1s; }\n"
            f"{selector}:hover::after {{ opacity: 1; transition-delay: 1s; }}\n")


def get_css():
    live, chevron = _mask(LIVE_ICON_SVG), _mask(CHEVRON_SVG)
    webcam = ".video-container:has(> .source-selection > button.selected:nth-child(2))"  # Gradio's webcam source chosen (upload is the first)
    tips = "".join((_tooltip(".video-container .source-selection > button"), _tooltip(".video-container .source-selection > button:nth-child(1)", "Upload a Video"),
                    _tooltip(".video-container .source-selection > button:nth-child(2)", "Record a Video Clip with the Webcam"),
                    _tooltip(".block:has(> .video-container) .icon-button-wrapper button[aria-label]"),
                    _tooltip("button.wangp-live-stop", "Turn the Camera Off and Leave Live Mode"),
                    _tooltip("button.wangp-live-chevron", "Choose the Camera")))
    return f"""
.wangp-camera-anchor {{ position: relative; gap: 0 !important; }}
.wangp-camera-anchor:not(:has(> .block:not(.hide):not(.hidden))) {{ display: none !important; }}
.wangp-camera-anchor > .block.hidden ~ *, .wangp-camera-anchor > .block.hide ~ * {{ display: none !important; }}
/* no outline (WanGP's button style draws one): the realtime half and the parts of the hybrid button */
/* (scoped as that style is, #component-0, and heavier: Gradio's rewriting of that style's :not() makes it weigh 1 id and 7 classes) */
#component-0 .wangp-camera-anchor.wangp-camera-anchor.wangp-camera-anchor .wangp-live-controls button.wangp-studio-button,
#component-0 .wangp-camera-anchor.wangp-camera-anchor.wangp-camera-anchor button.wangp-studio-button.wangp-live-access {{ box-shadow: none !important; outline: none !important; border-color: transparent !important; }}
/* the realtime half: the right half of the empty input's upload area (Gradio's upload keeps the left half), above its source buttons */
.wangp-camera-anchor > button.wangp-live-access {{ position: absolute !important; top: 34px; bottom: 37px; left: 50%; right: 0; z-index: 25; width: 50% !important; height: auto !important;
    min-width: 0 !important; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: var(--spacing-lg); padding: var(--spacing-lg) !important;
    border: none !important; border-left: 1px dashed var(--border-color-primary) !important; border-radius: 0 !important; background: var(--block-background-fill) !important;
    box-shadow: none !important; color: var(--block-label-text-color) !important; font-size: var(--text-lg) !important; font-weight: normal !important; white-space: normal; }}
.wangp-camera-anchor > button.wangp-live-access:hover {{ background: color-mix(in srgb, var(--color-accent) 8%, var(--block-background-fill)) !important; }}
.wangp-camera-anchor > button.wangp-live-access::before {{ content: ""; display: block; flex: 0 0 auto; width: 30px; height: 30px; background: var(--color-accent);
    -webkit-mask: {live} center / contain no-repeat; mask: {live} center / contain no-repeat; }}
.wangp-camera-anchor > button.wangp-live-access::after {{ content: "Edit what the camera films, as it films (started with Generate)"; font-size: var(--text-sm); opacity: 0.8; }}
/* shown while the input is empty with its upload source (not once a video, a camera or Gradio's webcam source is in it); Gradio's upload then */
/* takes the left half */
.wangp-camera-anchor > button.wangp-live-access.hidden, .wangp-camera-anchor > button.wangp-live-access.hide,
.wangp-camera-anchor:not(:has(> .block .upload-container > button)) > button.wangp-live-access {{ display: none !important; }}
.wangp-camera-anchor:has(> button.wangp-live-access:not(.hide):not(.hidden)) > .block .upload-container > button {{ width: 50% !important; }}
.wangp-camera-anchor:has(> button.wangp-live-access:not(.hide):not(.hidden)) > .block .upload-container > button:hover {{ background: color-mix(in srgb, var(--color-accent) 8%, transparent) !important; }}
/* the hybrid button over the preview: Start or Stop (the latter while the edit runs: live_media.js) and the camera chevron */
.wangp-camera-anchor > .wangp-live-controls {{ position: absolute !important; bottom: 52px; left: 50%; transform: translateX(-50%); z-index: 26; width: auto !important;
    flex-wrap: nowrap !important; gap: 0 !important; background: var(--background-fill-primary); border-radius: var(--radius-xl); box-shadow: var(--shadow-drop-lg); padding: 2px 4px !important; }}
.wangp-camera-anchor > .wangp-live-controls.hidden, .wangp-camera-anchor > .wangp-live-controls.hide {{ display: none !important; }}
/* the camera card is a still picture: its player bar would sit under the hybrid button */
.wangp-camera-anchor:has(> .wangp-live-controls:not(.hide):not(.hidden)) > .block .controls {{ visibility: hidden !important; }}
.wangp-camera-anchor > .wangp-live-controls:not(.hide):not(.hidden) {{ display: flex !important; flex-direction: row !important; align-items: center !important; }}
.wangp-live-controls button {{ display: inline-flex !important; flex-direction: row !important; align-items: center !important; justify-content: center !important;
    height: 30px !important; min-height: 30px !important; padding: 0 10px !important; margin: 0 !important; flex: 0 0 auto !important; width: auto !important;
    border: none !important; background: transparent !important; box-shadow: none !important; overflow: visible !important; white-space: nowrap; color: var(--body-text-color) !important; }}
.wangp-live-controls button.wangp-live-chevron {{ border-left: 1px solid var(--border-color-primary) !important; border-radius: 0 !important; }}
.wangp-live-controls button.wangp-live-stop::before {{ content: ""; display: inline-block; width: 9px; height: 9px; margin-right: 7px; border-radius: 1px; background: #d62c2c; }}
.wangp-live-controls button.wangp-live-chevron {{ width: 24px !important; min-width: 24px !important; padding: 0 !important; }}
.wangp-live-controls button.wangp-live-chevron > * {{ display: none; }}
.wangp-live-controls button.wangp-live-chevron::before {{ content: ""; display: block; width: 14px; height: 14px; margin: auto; background: var(--body-text-color);
    -webkit-mask: {chevron} center / contain no-repeat; mask: {chevron} center / contain no-repeat; }}
.wangp-camera-anchor > .wangp-camera-preview.hidden, .wangp-camera-anchor > .wangp-camera-preview.hide {{ display: none !important; }}
.wangp-camera-anchor > .wangp-camera-preview {{ position: absolute !important; inset: 34px 0 46px 0; z-index: 20; pointer-events: none; background: transparent;
    display: flex; align-items: center; justify-content: center; padding: 0 !important; border: none !important; }}
/* the camera card video under the preview, and its black player, are hidden while the preview shows */
.wangp-camera-anchor:has(> .wangp-camera-preview:not(.hidden):not(.hide)) > .block video,
.wangp-camera-anchor:has(> .wangp-camera-preview:not(.hidden):not(.hide)) > .block .wrap {{ visibility: hidden; }}
/* the camera's frames before a generation and the model-sized frames during it fill the same frame */
.wangp-camera-preview img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; margin: 0; }}
.wangp-camera-choice {{ position: absolute !important; bottom: 40px; left: 50%; transform: translateX(-50%); width: min(90%, 460px) !important; z-index: 31;
    box-shadow: var(--shadow-drop-lg); border: 1px solid var(--border-color-primary) !important; }}
.wangp-camera-choice .wrap {{ flex-direction: column; align-items: stretch; }}
/* Gradio's webcam source records a clip in the browser (a Control Video for any model): its prompt says so */
{webcam} .upload-container button > .wrap {{ font-size: 0 !important; }}
{webcam} .upload-container button > .wrap::after {{ content: "Click to Access Webcam to Record a Video Clip"; font-size: var(--text-lg); }}
/* once the webcam is open its picture takes the space above the source buttons (it took the whole height and pushed them out of view) */
{webcam} {{ display: flex; flex-direction: column; height: 100%; }}
{webcam} > .upload-container {{ flex: 1 1 auto; min-height: 0; height: auto !important; }}
{webcam} > .upload-container > .wrap {{ height: 100% !important; }}
{webcam} > .upload-container video {{ height: 100% !important; width: 100%; object-fit: contain; }}
{webcam} > .source-selection {{ flex: 0 0 auto; }}
{tips}"""
