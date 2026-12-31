# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models.help_shared import help_text, specialities

LICENSE_NOTE = ("**License:** Vidu S3 is released under the Vidu S3 Community Model License Agreement, which you must accept and follow. It does not allow "
                "use in the **European Union, the United Kingdom, the United States or the Republic of Korea** without a separate written authorization "
                "from Shengshu, and it forbids using the outputs to train other AI models. See `models/vidu_s3/LICENSE`.")

VIDU_S3_TEXT_ENCODER_INFOS = """How much RAM the text encoder (T5Gemma 9B) takes to read the prompt.
- **Auto** (default): the 16-bit or 8-bit encoder, as the Text Encoder Quantization setting picks (about 18.5 or 10 GB).
- **T5Gemma W4A8 (4-bit)**: 4-bit weights computed with 8-bit activations: about 6.5 GB (4.5 GB of Reserved RAM instead of 8 GB in 8-bit), so it loads faster and leaves more RAM to the rest. It reads prompts slightly less exactly, though avatar videos made with it matched those of the 8-bit encoder."""

VIDU_S3_EDITING_HELP = help_text("Vidu S3 Editing", f'''Edit a **Control Video** with a text instruction, optionally guided by one or two **Reference Images**. The edit keeps the source's motion and timing and its soundtrack, and is made as the video is read: the edit appears in the video gallery as soon as it starts, as a live item that plays each new part while the rest is still being edited (click it for full screen), and it becomes the saved video at the end.

### Resolution and Speed

The output follows the aspect ratio of the Control Video. The **Resolution** you choose only sets the editing size, and with it the speed. Measured on an RTX 5090 (24 frames per second of video), INT8 model / NVFP4 model, using memory profile 1 or 3 with enough VRAM for the model:

- **1080p choices** (about 768x1376 for 16:9): the released quality, 0.42x / 0.57x real time. This is the largest size the model makes: it edits at half this size (an area of 512x512, its training size) and its refiner doubles it, so the higher choices give the same size.
- **720p choices** (about 720x1290): 0.49x / 0.66x real time.
- **480p** (about 480x832): 1.1x / 1.5x real time.
- **256p choices** (about 384x672): faster than real time, with less detail; edits bind less precisely to the right person.

The **NVFP4** version (RTX 50 GPUs) keeps its feed-forward layers in 4-bit and the others in INT8: about 1.3x faster than the INT8 version with smaller files; its edits are slightly less precise.

The **W4A8** version, optimized for RTX 30 and RTX 40 GPUs with 16 to 24 GB of VRAM, keeps its main layers in 4-bit: the smallest download (about 8 GB against 14.5 GB in INT8). Its edits are slightly less precise than the NVFP4 version's.

**Video Encoder** selects Wan 2.2 or Tiny VAE for the video input and the last edited frame that guides the next update (feedback). Tiny VAE can speed up either step or both. Reference images always use Wan 2.2.

**Video Decoder** defaults to **LightVAE**. Try **DBM LightVAE** to reduce a fine grid on skin or backgrounds. It can soften close-ups and influence later frames through feedback. Choose **Tiny VAE** for speed or **Wan 2.2 VAE** for finer detail.

The first second of video is slower while the model prepares. Without VRAM preload, profiles 2 and 4 read the model's weights from RAM at every pass instead: several times slower (0.31x at 800x448 with the NVFP4 model), for cards or PCs that lack the memory.

### Length

**Number of Frames** is the maximum length edited from the start of the Control Video, counted at the selected frame rate. A shorter video is edited in full. The edit is written to disk as it is made, so long videos are not limited by memory.

**Early Stop** ends the edit and keeps what was edited so far as the saved video. **Abort** stops it and keeps nothing.

### Post Processing

Live upsamplers apply to each chunk, including camera edits. Both the live view and the recording show the result. **FSRCNN** enlarges each frame by ×1.5 or ×2. On compatible systems, **DLSS 5 Neural Rendering** refines or enlarges frames and **DLSS Frame Generation** inserts frames. Extra GPU work can cause a camera edit to skip more frames or a file edit to take longer. Film grain and audio post-processing apply to the saved file after editing. Use Late Post Processing for offline upsamplers.

### Live Camera

While the Control Video is empty, its right half reads **Start a Realtime Session** (the left half uploads a file as usual): a click on it turns on the first camera of the computer running WanGP, which becomes the video to edit, and the Control Video shows what it films. **Stop Live Camera** turns it off and leaves live mode; its chevron chooses another camera. Switching to another tab at the top of WanGP turns the camera off too. Then click **Generate**: the edit follows what the camera films, live, for at most **Number of Frames** (241 frames cover about 8 seconds at 30 fps). **Early Stop** ends it and keeps what was edited. The camera list also offers a **Simulated Camera** that plays the video previously in the Control Video as if it were filmed live, to try a live session without a camera.

The **webcam button** next to it records a video clip in your browser, which becomes the Control Video like an uploaded file (this works with any video model; it is not live).

A camera does not wait for the edit: when the edit is slower than real time (see the speeds above), the frames filmed in between are skipped, and the saved video keeps the moments actually edited at their real times (it plays at the camera's pace, with jumps). The camera's microphone is recorded into the saved video (it is not played during the edit, so there is no echo). Choose a resolution that runs at real time or faster for a smooth result (480p on an RTX 5090, with either model).

### Frame rate

Use **Misc. → Override Frames Per Second** for both videos and cameras.

- **Control Video fps** (default) keeps every frame and its original timing for a file. A camera follows its capture rate. When processing falls behind, the editor samples frames evenly over each update.
- A **fixed rate** resamples a file or camera to that rate. For a live camera it sets the maximum. **Model Default** selects 24 fps.
- **DLSS Frame Generation** applies afterwards. For example, a 30 fps file edited at 15 fps with 2× frame generation plays at 30 fps.

A file starts at its first frame. Longer live sessions use the first few updates to warm up before the preview and recording begin.

**Live Preview** plays camera updates smoothly by default. **Latest Frame per Update** shows only the newest frame to reduce preview delay. Both options record every generated frame.

### KV Cache

The model keeps what it needs of the frames already made (their keys and values). It stays in video memory as far as there is room and goes to system RAM beyond, so long or high-resolution videos also run on smaller cards (more slowly once part of it is in RAM).

- **16-bit** (default): the exact result.
- **INT8**: half the memory for that cache, so more of it stays in video memory on smaller cards. The result differs slightly (same scene, person and motion; small differences in poses and details).

### Stats Overlay

**Stats Overlay** shows in the upper left corner of the live view the frames shown per second, the time each chunk of 4 frames takes, the edit's speed against real time (1.00x or more: every frame of the source can be edited), the frames skipped and, for a camera, the delay between a moment filmed and its edited picture on screen. The saved video does not have it.

### References

Without a reference image the instruction alone describes the edit. With one or two reference images (an outfit, a character, an object, a background), describe in the instruction how each is used.

{LICENSE_NOTE}''', '''### Edit Captions

Vidu S3 was trained on structured captions of six sections, each section name alone on its line (written without `#`, which WanGP reads as a comment), followed by lines that declare labels: `<Video1>` is the source video, `<Image1>` / `<Image2>` the reference images, `<Subject1>`, `<Scene1>`... the edited entities. These captions give the strongest and most precise edits:

```text
Multimodal Input Description
<Video1>: The reference source video.

Visual Style
Preserve the source video's overall visual style and scene lighting outside the declared edits.

Static Description
<Subject1>: The woman with red hair dancing in <Video1>, wearing <Subject2>.
<Subject2>: A bright red satin evening gown, floor-length, sleeveless.
<Scene1>: The existing outdoor dance ground and crowd in <Video1>.

Retention Analysis
<Subject1>: Preserve the woman's identity, face, hair, placement and movements.
<Subject2>: Replace only the woman's top and skirt with the red gown, preserving natural drape and occlusion.
<Scene1>: Preserve the original setting, other people and layout.
<Video1>: fully_preserved for source identities, motion, camera movement, framing and timing.

Shot Overview
Replace the woman's outfit on <Subject1> with the red gown <Subject2>. Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.

Frame Overlays
Preserve existing screen overlays outside the declared edit scope.
```

A short instruction alone is placed in a generic caption: edits are much weaker, often not applied at all (an added hat), or land on the wrong person. **Enhance Prompt** writes the caption for you from a short instruction in any language: choose **An Edit Caption from the Instruction, the Video to Edit and the Reference Images** once the video to edit is given (a file, or a camera with Start a Realtime Session: the enhancer refuses to run without it), so that it sees the video's first frame (or what the camera films) and your reference images, names who or what to edit by their appearance, and describes the result. Check the caption, then generate. For example, from:

```text
add a pirate hat to the man
```''', '''Video-to-video editing that keeps the source motion, timing and soundtrack. Control Video: `video_guide` (required, `video_prompt_type` "UV"); optional 1-2 reference images (`video_prompt_type` "UVI", `image_refs`). `video_guide` may also be a live camera of the machine running WanGP: "camera://<device name>" (Windows DirectShow name, Linux /dev/videoN, macOS AVFoundation index) or "camera://file:<video path>" (a video played as a camera); a camera is edited live for at most `video_length` frames, skips frames when the edit is slower than real time and records the camera's microphone (camera://Name?audio=Microphone name to choose it, audio=none for no sound). `force_fps` defaults to "control" (every file frame at its original time, camera capture rate with even sampling when slower). A numeric string resamples files and caps the camera rate. An empty string selects the model default of 24 fps. Temporal upsampling applies after editing. `custom_settings.kv_cache`: "bf16" (default, exact) or "int8" (the cached frames' keys and values in INT8, the reference images, caption and source frame kept 16-bit: half the memory, slightly different result); either way the cache stays in VRAM as far as it fits and goes to RAM beyond. A camera edit's first chunks (about 1-2 s) are a warm-up, not shown or recorded: the output starts after them. `custom_settings.live_stats` "on" draws the live view's figures (fps shown, ms per chunk, speed against real time, frames skipped) in its upper left corner, not in the recording. Output aspect ratio follows the source; `resolution` only sets the working size and speed (1920x1088 class = released quality, 720p faster, 540p and below fastest). `video_length` = maximum frames edited at the selected rate before temporal upsampling (the recording goes to disk: no frame limit). Early Stop keeps what was edited, Abort nothing. Use only realtime upsamplers from video post-processing discovery for the live view and recording, including cameras. Set `spatial_upsampling` (e.g. "fsrcnn*2") to enlarge frames or `temporal_upsampling` (e.g. "dlssg*2" on supported hardware) to increase frame rate. Film grain applies to a video file's saved edit afterwards (refused with a camera); audio post-processing is refused (apply it afterwards). Other upsamplers: Late Post Processing on the saved video. Output size at most about 1376x768 (16:9): the backbone works at 512x512 area and the refiner doubles it. Steps and guidance are fixed (distilled). The video is edited chunk by chunk and shown live in the video gallery while it is made. License: Vidu S3 Community Model License; not allowed in the EU, UK, US or Korea without written authorization.''',
'''Best: the six-section caption (section names alone on their lines, without #: Multimodal Input Description, Visual Style, Static Description, Retention Analysis, Shot Overview, Frame Overlays), with label declarations `<Video1>`, `<Image1>`, `<Subject1>`, `<Scene1>` per line. A short instruction alone (wrapped in a generic caption) gives much weaker edits, often not applied (an added object) or bound to the wrong person. The prompt enhancer mode "TI" (`prompt_enhancer`) writes the six-section caption from a short instruction in any language, reading the Control Video's first frame (or the camera's picture) and the reference images; "T" writes it from the instruction alone.''')
VIDU_S3_EDITING_HELP["specialities"] = specialities("video editing")

VIDU_S3_AVATAR_HELP = help_text("Vidu S3 Avatar", f'''Animate a **portrait** (the Start Image) so that the person talks, sings or moves to a **driving audio**, following your directions; up to three **Reference Images** can bring in clothes, props or a background.

**Video Encoder** controls the last frame used for feedback during full refinement. Tiny VAE speeds up this step. The portrait and references always use Wan 2.2. Direct mode skips feedback. **Video Decoder** selects DBM LightVAE by default, Tiny VAE for speed or full Wan 2.2 for finer detail.

### Inputs

- **Start Image**: the portrait. It is the first frame of the video and sets the person, the setting and the framing.
- **Driving Audio**: a voice or a song. The lips follow it and the video stops when it ends (or at the chosen length, whichever comes first). The saved video carries this audio.
- **Live Microphone** (the button under the Driving Audio): the person speaks or sings as you do, half a second behind, from Generate until **Early Stop** or the chosen length. The saved video carries what the microphone heard. Choose the button again to stop using the microphone.
- **Reference Images** (optional, up to three): objects, outfits or backgrounds that the directions bring into the video, named `<Image1>` to `<Image3>` in the prompt in their order.

### Resolution and Speed

The output follows the aspect ratio of the portrait. The **Resolution** you choose only sets the generation size: the 1080p choices give about 768x1376 for 16:9 (the released quality), smaller choices are faster with less detail. The model works half a second at a time and shows each piece live in the gallery while the rest is made. **Early Stop** ends the video and keeps what was made; **Abort** keeps nothing.

The Post Processing tab offers real-time upsamplers for the live view and recording. **FSRCNN** enlarges each frame by ×1.5 or ×2. On compatible systems, **DLSS 5 Neural Rendering** refines or enlarges frames and **DLSS Frame Generation** inserts frames. Extra GPU work can increase the delay before playback.

**Live Audio** (off by default) plays the driving audio in the live view along with the pictures. It is smooth when the video is made faster than it plays (480p on a fast GPU); slower generations play the sound in pieces, each with its pictures. It never plays a live microphone back (it would echo).

### KV Cache

The model keeps what it needs of the frames already made (their keys and values). It stays in video memory as far as there is room and goes to system RAM beyond, so long or high-resolution videos also run on smaller cards (more slowly once part of it is in RAM).

- **16-bit** (default): the exact result.
- **INT8**: half the memory for that cache, so more of it stays in video memory on smaller cards. The result differs slightly (same scene, person and motion; small differences in poses and details).

### Directions

The mouth follows the audio, not the text: the prompt says what the person does (expressions, gestures, head and body moves, the camera). A short direction works, placed in a generic caption; the full caption format below gives the most control, and a timeline gives different directions to different moments of the video.

{LICENSE_NOTE}''', '''A **caption** in seven sections, each name alone on its line (without #), as the model was trained on:

```text
Multimodal Input Description
None

Visual Style
A photorealistic smartphone video in a warm living room, soft daylight on her face.

Static Description
<Subject1>: The young woman from the first frame, with long dark hair, a cream knit sweater and small gold earrings.
<Scene1>: The same living room from the first frame, with a grey sofa and a plant on the left.

Retention Analysis
None

Shot Overview
In <Scene1>, <Subject1> greets the viewer warmly, then laughs and tilts her head.

Dynamic Description
At 0.0-4.0 seconds, the camera stays fixed in the close-up of the first frame. <Subject1> looks into the lens with a bright smile, raises her right hand in a small wave, then lowers it and laughs, tilting her head to the side. Her mouth and jaw articulate naturally with her speech.

Frame Overlays
The frame is clean, with no subtitles or watermarks.
```

- Write no spoken words or sound cues: the lips follow the audio.
- **Dynamic Description** starts with `At 0.0-T seconds,` (T the length of the segment) and describes framing, expressions, gestures and mouth articulation in present tense.
- With Reference Images, list them under **Multimodal Input Description** (`<Image1>: a red silk scarf`) and bind each one under **Retention Analysis** (`<Subject2>: <Image1> fully_preserved - the red silk scarf`).
- **A timeline** gives each part of the video its own caption, as a JSON list (segments of 3 to 5 seconds, one after the other from 0):

```text
[{"time_range": [0, 4], "prompt": "# Multimodal Input Description\\nNone\\n\\n# Visual Style\\n..."},
 {"time_range": [4, 8], "prompt": "..."}]
```

- **Parts with their own durations and reference images**: start a line with `[/duration=4s]` (seconds; a plain number is frames, 24 per second) and optionally `[/refs=1,3]` or `[/refs=1-2]` (the reference images of that part by their position, `none` for none). The text after it, a direction or a caption, applies to that part; a part without a duration shares the rest of the video. More than three reference images can be given for the whole video, as long as each part uses three at most.

```text
[/duration=3s, /refs=none]
She greets the viewer warmly.
[/refs=1]
At 0.5 seconds the room behind her is replaced by the beach of <Image1>; she glances at it, amazed.
```

A short direction alone (`She smiles and waves at the camera.`) is placed in a generic caption of the seven sections.''', '''Portrait animation driven by audio (talking head / singing / gestures). Inputs: Start Image `image_start` (`image_prompt_type` "S", required: the first frame, person, setting, framing); driving audio `audio_guide` (required, `audio_prompt_type` "A": lip sync follows it; the video ends with the audio or at `video_length`, whichever comes first; output keeps this audio); optional up to 3 reference images (`video_prompt_type` "I", `image_refs`: outfits, props, backgrounds, named <Image1>..<Image3>). Output aspect follows the portrait; `resolution` sets the size (1080p class = released quality ~768x1376). Use only realtime upsamplers from video post-processing discovery for the live view and recording. Set `spatial_upsampling` (e.g. "fsrcnn*2") to enlarge frames or `temporal_upsampling` (e.g. "dlssg*2" on supported hardware) to increase frame rate. Live microphone: the Live Microphone button sets `audio_guide` to a placeholder standing for a microphone; the model then reads it live (0.5 s behind) until Early Stop or `video_length`, output keeps the recorded audio. `custom_settings.live_audio` "on" plays a file's driving audio in the live view (smooth only when generation is real time, e.g. 480p). `custom_settings.kv_cache`: "bf16" (default, exact), "int8" (53% of the 16-bit cache) or "q4" (28%). The compressed formats can change motion and detail. The video cache stays in VRAM as far as it fits and goes to RAM beyond. Streams live chunk by chunk (0.5 s); Early Stop keeps what was made. 24 fps. License: not for use in the EU, UK, US or Korea without authorization from Shengshu.''',
'''Best: a seven-section caption (section names alone on their lines, without #: Multimodal Input Description, Visual Style, Static Description, Retention Analysis, Shot Overview, Dynamic Description, Frame Overlays); <Subject1>/<Scene1> labels; Dynamic Description starts "At 0.0-T seconds," (T = segment length), present tense, gestures, expressions, camera; no spoken words (lips follow the audio); "None" in Multimodal Input Description and Retention Analysis without reference images. Timeline: JSON list [{"time_range": [start, end], "prompt": "<seven-section caption with \\n>"}...], chronological, from 0, segments of 3-5 s. Parts: lines starting with [/duration=4s] (frames without "s") and [/refs=1,3] / [/refs=1-2] / [/refs=none] (that part's reference images by position, max 3 per part; <Image1> = its first) open segments; JSON items accept "refs": [1, 3]. A plain direction is wrapped in a generic caption.''')
VIDU_S3_AVATAR_HELP["specialities"] = specialities("lip sync")

VTUBER_HELP = help_text("Vidu S3 Live VTuber", f"""Upload the avatar portrait once as the **Start Image**. It sets the avatar's appearance and opening frame. Leave **Extra References** on **Start Image Only** unless you want to guide an outfit, prop or background. You can drive a close-up portrait with just your head in view. Start facing the camera with both eyes visible. The avatar can soften or miss a turn in the first second.

- Under **Configs → Live VTuber**, **Faster** is the default. It uses three passes for the opening update, then two with PDD, and the slim Q4 refiner from Soulmancer. The refiner follows the Q4 preference in Performance even with the standard backbone. **More precision** keeps all three passes and the original full refiner. Try it if fine detail or rapid gestures look soft. Both choices keep pose tracking and audio sync.
- **Pose Alignment to Start Image** applies to webcams and recorded performances. **Auto Alignment** matches the position and size of your face to the portrait once, using the eyes or, if needed, the shoulders. You can start off-center. The same adjustment applies to your whole pose as you move. Restart the session to recalibrate if you move the camera.
- **Face Alignment** uses only the eyes for calibration. **Off** keeps the original framing and center crop. If WanGP cannot find usable landmarks in the Start Image, it keeps the original framing. Pre-rendered pose maps pass through unchanged.

- For a webcam, select **Extract Pose from Performance**, click **Start a Realtime Session** and select **Video Soundtrack or Camera Microphone**. WanGP uses the camera and microphone on the machine running WanGP. Click **Generate** to begin. The microphone starts after initial model preparation. The recording includes your voice. The live view avoids microphone playback to prevent echo.
- **Extract Pose from Performance** tracks body, face and hands as frames arrive. Pose processing overlaps generation. Start with Q4 at 480p for lower memory use. For real-time use, enable **VRAM Preload** or choose profile **1**, **3** or **3+**. **Early Stop** keeps the completed part.
- **Override Frames Per Second** defaults to **Control Video fps**. A recording keeps its original timing. A fixed rate resamples it. Vidu generates at 24 fps on the speech clock, so a faster recording can show repeated frames. The webcam follows the microphone at 24 fps before frame generation.
- Turn on **Live Stats** to see output FPS, time per update, speed and skipped frames. The overlay appears on the live stream, including OBS, and stays out of the saved video.
- With a webcam and live microphone, **Lower Latency** uses eight frames per update. It can change motion or lip sync. Use **Original** for the released 12-frame timing or if the GPU falls behind. If the GPU falls behind, the picture can hold or skip forward. The microphone continues uninterrupted. Files use 12 frames per update.
- To send live webcam output to **OBS Studio**, set **OBS Browser Source** to **On · Video and Microphone** before Generate. On the same computer, add a Browser Source with `http://127.0.0.1:7860/gradio_api/wangp_obs` using your WanGP port. Enable **Control audio via OBS** and mute any separate copy of the microphone in OBS. Match the source size and frame rate to the output, including any DLSS enlargement. Open the source before Generate to hear the full session. It stays transparent between sessions. If WanGP requires sign-in, first open its home page in the same Browser Source and sign in via **Interact**. Use **Interact** if prompted to start audio.
- **Use Rendered Pose Map** accepts an existing skeleton video such as the SDPose clips provided by DiffSynth. Pose extraction is skipped.
- Choose **Separate Driving Audio** for a silent pose map or a replacement voice.
- On supported systems, use **Post Processing** to enlarge the live preview and recording with **DLSS 5 Neural Rendering**, increase playback frame rate with **DLSS Frame Generation**, or use both. For example, ×2 frame generation produces 48 fps from 24 fps. The camera and microphone keep their original timing. Extra GPU work can increase latency.

The portrait supplies the opening frame. Each full half-second of a recorded performance drives 12 model frames. The shortest of the video, audio and requested duration limits the result. Reference images can guide clothes, props and backgrounds. Live Directions can change the prompt during generation.

{LICENSE_NOTE}""", VIDU_S3_AVATAR_HELP["prompt_infos"],
"""Pose-driven portrait animation. The default Faster configuration uses PDD after the opening update and a slim Q4 refiner. Use config="vtuber=original" for More precision with three passes and the original full refiner. Supply image_start (S), video_guide (PV for a recording or live camera, UV for rendered pose maps) and audio_prompt_type K for the video soundtrack or camera microphone, or A with audio_guide for separate audio. Optional I adds up to three image_refs. PV automatically aligns the face to the Start Image once, with shoulders as a fallback. The whole body is optional. PV1 uses face landmarks only for alignment. PV2 turns alignment off. UV bypasses alignment. For real-time use enable VRAM Preload or select profile 1, 3 or 3+. Set custom_settings.live_stats to "on" for stream statistics. The default force_fps "control" follows the recording timestamps. Vidu generates at 24 fps on the speech clock, resampling for the recording before upsampling. Use available realtime upsamplers for the live preview and recording. On compatible hardware, spatial_upsampling "dlss5*2" doubles each dimension and temporal_upsampling "dlssg*2" doubles the output rate. They can be combined. A live camera with microphone supports custom_settings.camera_update "8" (lower latency, experimental) or "12" (original). Set custom_settings.obs_output to "on" only when requested to share webcam output and microphone with the local OBS Browser Source at /gradio_api/wangp_obs. The setting defaults to "off". Speech plays continuously even when video frames are skipped. Recorded performances use 12-frame model updates. The Vidu S3 license applies.""",
VIDU_S3_AVATAR_HELP["deepy_prompt_infos"].removeprefix("### Prompt\n\n"),
sources=("https://www.modelscope.cn/models/DiffSynth-Studio/Vidu-S3-VTuber",))
VTUBER_HELP["specialities"] = specialities("motion transfer", "lip sync")
