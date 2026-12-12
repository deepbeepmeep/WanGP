# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models.help_shared import help_text, specialities

LICENSE_NOTE = ("**License:** Vidu S3 is released under the Vidu S3 Community Model License Agreement, which you must accept and follow. It does not allow "
                "use in the **European Union, the United Kingdom, the United States or the Republic of Korea** without a separate written authorization "
                "from Shengshu, and it forbids using the outputs to train other AI models. See `models/vidu_s3/LICENSE`.")

VIDU_S3_DECODER_INFOS = """Which decoder turns the edited video into frames.
- **LightVAE** (default): the light decoder Vidu S3 was released with, a quarter of the Wan 2.2 decoder's width. It keeps the edit live: about 30 ms per 4 frames at the 1080p choices on an RTX 5090.
- **Wan 2.2 VAE (higher quality)**: the full decoder of the same VAE: sharper textures and fine detail, but about 13 times slower (about 0.4 s per 4 frames at the 1080p choices) and about 4 GB more VRAM, so the edit runs well below real time. For edits of video files you watch afterwards. The VAE Tiling setting applies to it.
Encoding always uses the Wan 2.2 VAE encoder."""

VIDU_S3_TEXT_ENCODER_INFOS = """How much RAM the text encoder (T5Gemma 9B) takes to read the prompt.
- **Auto** (default): the 16-bit or 8-bit encoder, as the Text Encoder Quantization setting picks (about 18.5 or 10 GB).
- **T5Gemma W4A8 (4-bit)**: 4-bit weights computed with 8-bit activations: about 6.5 GB (4.5 GB of Reserved RAM instead of 8 GB in 8-bit), so it loads faster and leaves more RAM to the rest. It reads prompts slightly less exactly, though avatar videos made with it matched those of the 8-bit encoder."""

VIDU_S3_EDITING_HELP = help_text("Vidu S3 Editing", f'''Edit a **Control Video** with a text instruction, optionally guided by one or two **Reference Images**. The edit keeps the source's motion and timing and its soundtrack, and is made as the video is read: the edit appears in the video gallery as soon as it starts, as a live item that plays each new part while the rest is still being edited (click it for full screen), and it becomes the saved video at the end.

### Resolution and Speed

The output follows the aspect ratio of the Control Video. The **Resolution** you choose only sets the editing size, and with it the speed. Measured on an RTX 5090 (24 frames per second of video), INT8 model / NVFP4 model, with the memory profile 1 or 3 (or a VRAM Preload), which keep the model in VRAM once its first second is edited:

- **1080p choices** (about 768x1376 for 16:9): the released quality, 0.42x / 0.57x real time. This is the largest size the model makes: it edits at half this size (an area of 512x512, its training size) and its refiner doubles it, so the higher choices give the same size.
- **720p choices** (about 720x1290): 0.49x / 0.66x real time.
- **480p** (about 480x832): 1.1x / 1.5x real time (a camera at 480p is edited at its full pace with either model).
- **256p choices** (about 384x672): faster than real time, with less detail; edits bind less precisely to the right person.

The **NVFP4** version (RTX 50 GPUs) keeps its feed-forward layers in 4-bit and the others in INT8: about 1.3x faster than the INT8 version with smaller files; its edits are slightly less precise.

The **W4A8** version, optimized for RTX 30 and RTX 40 GPUs with 16 to 24 GB of VRAM, keeps its main layers in 4-bit: the smallest download (about 8 GB against 14.5 GB in INT8). Its edits are slightly less precise than the NVFP4 version's.

The **Video Decoder** choice (next to the model's loading options) trades this speed for detail: the full Wan 2.2 decoder gives sharper frames for edits watched afterwards, at about half these speeds at the 1080p choices.

The first second of video is slower while the model prepares. The profiles 2 and 4 read the model's weights from RAM at every pass instead: several times slower (0.31x at 800x448 with the NVFP4 model), for cards or PCs that lack the memory.

### Length

**Number of Frames** is the maximum length edited from the start of the Control Video (24 frames per second); a shorter video is edited whole. The edit is written to disk as it is made, so long videos are not limited by memory.

**Early Stop** ends the edit and keeps what was edited so far as the saved video. **Abort** stops it and keeps nothing.

### Post Processing

The only upsamplers offered are DLSS ones, which the model applies to each chunk as it is edited: the live view and the saved video show them, with a live camera too. **DLSS 5 Neural Rendering** (RTX GPUs on Windows) refines the frames and can enlarge them (x1.5 to x3); **DLSS Frame Generation** adds in-between frames (x2 doubles the frame rate). They cost GPU time beside the edit: a camera edit then skips more frames, a file edit takes longer. Film grain is applied to a video file's saved edit afterwards (not available with a camera), and audio post-processing too. Other upsamplers remain available on the saved video through Late Post Processing.

### Live Camera

While the Control Video is empty, its right half reads **Start a Realtime Session** (the left half uploads a file as usual): a click on it turns on the first camera of the computer running WanGP, which becomes the video to edit, and the Control Video shows what it films. **Stop Live Camera** turns it off and leaves live mode; its chevron chooses another camera. Switching to another tab at the top of WanGP turns the camera off too. Then click **Generate**: the edit follows what the camera films, live, for at most **Number of Frames** (241 frames = 10 seconds); **Early Stop** ends it and keeps what was edited. The camera list also offers a **Simulated Camera** that plays the video previously in the Control Video as if it were filmed live, to try a live session without a camera.

The **webcam button** next to it records a video clip in your browser, which becomes the Control Video like an uploaded file (this works with any video model; it is not live).

A camera does not wait for the edit: when the edit is slower than real time (see the speeds above), the frames filmed in between are skipped, and the saved video keeps the moments actually edited at their real times (it plays at the camera's pace, with jumps). The camera's microphone is recorded into the saved video (it is not played during the edit, so there is no echo). Choose a resolution that runs at real time or faster for a smooth result (480p on an RTX 5090, with either model).

### Pace and Frame Rate

**Pace and Frame Rate** chooses between editing every frame and keeping up with the video:
- **Every Frame at 24 fps** (default): every frame of a video file is edited. When the edit is slower than real time, the live view falls behind the video, and the saved video has every frame.
- **Real Time, up to 24 fps**: the video plays on its own clock while it is edited. When the edit is slower than real time, it takes frames evenly spread over the video (for example one every 75 ms at the 1080p choices on an RTX 5090, instead of 42 ms) rather than skipping whole stretches: the motion stays regular, at a lower frame rate. The saved video lasts as long as the source and its soundtrack stays in sync.
- **Real Time, Unlock FPS**: the same, but when the edit is fast enough the frame rate can go above 24, up to the video's or camera's own rate (30 frames a second for most webcams, at the 480p choices).

A live camera always runs in real time (Every Frame then works as up to 24 fps). Its first second or two is a warm-up: the model edits it to get ready, but it is neither shown nor recorded, so the live view and the saved video start directly at their normal pace and delay. A video file is always edited from its first frame.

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
```''', '''Video-to-video editing that keeps the source motion, timing and soundtrack. Control Video: `video_guide` (required, `video_prompt_type` "UV"); optional 1-2 reference images (`video_prompt_type` "UVI", `image_refs`). `video_guide` may also be a live camera of the machine running WanGP: "camera://<device name>" (Windows DirectShow name, Linux /dev/videoN, macOS AVFoundation index) or "camera://file:<video path>" (a video played as a camera); a camera is edited live for at most `video_length` frames, skips frames when the edit is slower than real time and records the camera's microphone (camera://Name?audio=Microphone name to choose it, audio=none for no sound). `custom_settings.frame_skipping`: "off" (default) edits every frame of a file at 24 fps; "on" reads the source on its own clock, resampled evenly when the edit is slower than real time, at up to 24 fps (output at the source's duration, soundtrack in sync); "unlock" the same at up to the source's own frame rate (e.g. 30 fps webcams). Cameras always run on their clock ("off" acts as "on"). `custom_settings.kv_cache`: "bf16" (default, exact) or "int8" (the cached frames' keys and values in INT8, the reference images, caption and source frame kept 16-bit: half the memory, slightly different result); either way the cache stays in VRAM as far as it fits and goes to RAM beyond. A camera edit's first chunks (about 1-2 s) are a warm-up, not shown or recorded: the output starts after them. `custom_settings.live_stats` "on" draws the live view's figures (fps shown, ms per chunk, speed against real time, frames skipped) in its upper left corner, not in the recording. Output aspect ratio follows the source; `resolution` only sets the working size and speed (1920x1088 class = released quality, 720p faster, 540p and below fastest). `video_length` = maximum frames edited at 24 fps (the recording goes to disk: no frame limit). Early Stop keeps what was edited, Abort nothing. Upsampling: only `spatial_upsampling` "dlss5*<1|1.5|1.724|2|3>" (DLSS 5 Neural Rendering) and `temporal_upsampling` "dlssg*<2..6, as the GPU allows>" (DLSS Frame Generation, multiplies the frame rate), RTX GPUs on Windows; the model applies them to each chunk as it is made (live view and recording, cameras included), at a GPU cost beside the edit. Film grain applies to a video file's saved edit afterwards (refused with a camera); audio post-processing is refused (apply it afterwards). Other upsamplers: Late Post Processing on the saved video. Output size at most about 1376x768 (16:9): the backbone works at 512x512 area and the refiner doubles it. Steps and guidance are fixed (distilled). The video is edited chunk by chunk and shown live in the video gallery while it is made. License: Vidu S3 Community Model License; not allowed in the EU, UK, US or Korea without written authorization.''',
'''Best: the six-section caption (section names alone on their lines, without #: Multimodal Input Description, Visual Style, Static Description, Retention Analysis, Shot Overview, Frame Overlays), with label declarations `<Video1>`, `<Image1>`, `<Subject1>`, `<Scene1>` per line. A short instruction alone (wrapped in a generic caption) gives much weaker edits, often not applied (an added object) or bound to the wrong person. The prompt enhancer mode "TI" (`prompt_enhancer`) writes the six-section caption from a short instruction in any language, reading the Control Video's first frame (or the camera's picture) and the reference images; "T" writes it from the instruction alone.''')
VIDU_S3_EDITING_HELP["specialities"] = specialities("video editing")

VIDU_S3_AVATAR_HELP = help_text("Vidu S3 Avatar", f'''Animate a **portrait** (the Start Image) so that the person talks, sings or moves to a **driving audio**, following your directions; up to three **Reference Images** can bring in clothes, props or a background.

### Inputs

- **Start Image**: the portrait. It is the first frame of the video and sets the person, the setting and the framing.
- **Driving Audio**: a voice or a song. The lips follow it and the video stops when it ends (or at the chosen length, whichever comes first). The saved video carries this audio.
- **Live Microphone** (the button under the Driving Audio): the person speaks or sings as you do, half a second behind, from Generate until **Early Stop** or the chosen length. The saved video carries what the microphone heard. Choose the button again to stop using the microphone.
- **Reference Images** (optional, up to three): objects, outfits or backgrounds that the directions bring into the video, named `<Image1>` to `<Image3>` in the prompt in their order.

### Resolution and Speed

The output follows the aspect ratio of the portrait. The **Resolution** you choose only sets the generation size: the 1080p choices give about 768x1376 for 16:9 (the released quality), smaller choices are faster with less detail. The model works half a second at a time and shows each piece live in the gallery while the rest is made. **Early Stop** ends the video and keeps what was made; **Abort** keeps nothing.

**DLSS** (Post Processing tab, RTX GPUs on Windows) is the exception: the model applies it to each piece as it is made, so the live view and the saved video show it, with a camera too. **DLSS 5 Neural Rendering** refines the frames and can enlarge them (x1.5 to x3), **DLSS Frame Generation** adds in-between frames (x2 doubles the frame rate). Both cost GPU time beside the model: on a slower edit the live view falls further behind real time.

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

A short direction alone (`She smiles and waves at the camera.`) is placed in a generic caption of the seven sections.''', '''Portrait animation driven by audio (talking head / singing / gestures). Inputs: Start Image `image_start` (`image_prompt_type` "S", required: the first frame, person, setting, framing); driving audio `audio_guide` (required, `audio_prompt_type` "A": lip sync follows it; the video ends with the audio or at `video_length`, whichever comes first; output keeps this audio); optional up to 3 reference images (`video_prompt_type` "I", `image_refs`: outfits, props, backgrounds, named <Image1>..<Image3>). Output aspect follows the portrait; `resolution` sets the size (1080p class = released quality ~768x1376). Upsampling: only `spatial_upsampling` "dlss5*<1|1.5|1.724|2|3>" and `temporal_upsampling` "dlssg*<2..6, as the GPU allows>" (DLSS, RTX GPUs on Windows), applied by the model to each chunk (live view and recording). Live microphone: the Live Microphone button sets `audio_guide` to a placeholder standing for a microphone; the model then reads it live (0.5 s behind) until Early Stop or `video_length`, output keeps the recorded audio. `custom_settings.live_audio` "on" plays a file's driving audio in the live view (smooth only when generation is real time, e.g. 480p). `custom_settings.kv_cache`: "bf16" (default, exact) or "int8" (the cached frames' keys and values in INT8: half that memory, slightly different poses and details, same scene and person); either way the cache stays in VRAM as far as it fits and goes to RAM beyond. Streams live chunk by chunk (0.5 s); Early Stop keeps what was made. 24 fps. License: not for use in the EU, UK, US or Korea without authorization from Shengshu.''',
'''Best: a seven-section caption (section names alone on their lines, without #: Multimodal Input Description, Visual Style, Static Description, Retention Analysis, Shot Overview, Dynamic Description, Frame Overlays); <Subject1>/<Scene1> labels; Dynamic Description starts "At 0.0-T seconds," (T = segment length), present tense, gestures, expressions, camera; no spoken words (lips follow the audio); "None" in Multimodal Input Description and Retention Analysis without reference images. Timeline: JSON list [{"time_range": [start, end], "prompt": "<seven-section caption with \\n>"}...], chronological, from 0, segments of 3-5 s. Parts: lines starting with [/duration=4s] (frames without "s") and [/refs=1,3] / [/refs=1-2] / [/refs=none] (that part's reference images by position, max 3 per part; <Image1> = its first) open segments; JSON items accept "refs": [1, 3]. A plain direction is wrapped in a generic caption.''')
VIDU_S3_AVATAR_HELP["specialities"] = specialities("lip sync")
