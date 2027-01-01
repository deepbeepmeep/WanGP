# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
FULL_WEIGHTS = """Choose **Q4**, **Q2** or **Q1.5** in the model list. They share LoRAs, profiles, the text encoder and codecs. Allow extra space for the encoder and codecs.

**Q4** follows your Q4 preference in Performance. Auto uses the GPU to choose a release. You can also override the preference for one generation.

**Q4 Activations** applies to NVFP4 and W4A4 on supported GPUs. **More precise** (default) adds a second term to correct activation rounding in dense layers and routed experts. **Faster** uses one term. Both use the same checkpoint and calibrated scales. This setting leaves W4A8 and the automatic 8-bit activation path for INT4 ConvRot on RTX 50 series GPUs unchanged.

- [NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) uses 272 GB in 41 parts. Auto chooses it on Blackwell. WanGP also downloads [calibrated scales](https://huggingface.co/DeepBeepMeep/Magi_2/blob/main/magi2_full_nvfp4_two_term_scales_dbm.safetensors) (1.13 GB). The second term requires a compatible WGPKernels build.
- [W4A8 ConvRot](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot) uses 275 GB in 41 parts, plus [calibrated group and channel scales](https://huggingface.co/DeepBeepMeep/Magi_2/blob/main/magi2_full_w4a8_convrot_scales_dbm.safetensors) (1.15 GB). Its INT8 computation also works on NVIDIA GPUs without native FP4 hardware.
- The **W4A4** preference selects [INT4 ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot), 245 GB in 41 parts, plus [calibrated scales](https://huggingface.co/DeepBeepMeep/Magi_2/blob/main/magi2_full_int4_convrot_scales_dbm.safetensors) (566 MB). With compatible kernels, RTX 50 series GPUs use 8-bit activations for linear layers and routed experts. Other supported NVIDIA GPUs use 4-bit activations.

**Q2** uses [QTIP 2-bit](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) (137 GB). Start here to reduce disk reads and memory use.

**Q1.5** uses QTIP-1.5-Mix (113 GB). It packs most experts more tightly and may soften fine details.

Use fast local storage. With less RAM than the checkpoint size the computer may reread much of it on every step."""

FULL_INFOS = """### MAGI-2 Full 482B
Describe a scene and its sound, optionally supplying a **start image**. The first frame stays fixed. Use an image that matches the output aspect ratio.

**References** can guide the character, setting, movement and sound while leaving the opening shot free. Use **Reference Images** for a character or setting. The main subject option also sets the output dimensions from the first image. You can combine references with a fixed start image.

**Reference Image Size** applies to each still. **0 (Auto)** uses MAGI-2's original sizes, about one megapixel each. **100%** targets the pixel count of one output frame. **200%** doubles that pixel count. Lower values can save memory and time at the cost of fine detail. The slider leaves the output size, start frame and videos unchanged.

**Reference Videos** guide the scene or motion freely. They do not lock the output to the source timeline. MAGI-2 samples them at 12.5 fps. Each frame fits the output frame's pixel budget, capped at 896 × 513 pixels in area and aligned to 16 pixels. Smaller clips stay at their own size when aligned.

Name your references `ref_1`, `ref_2` and so on, counting images first, videos next and separate audio clips last. A start image has no reference number. When you select **Use Reference Video Soundtracks as Audio References**, each soundtrack shares its video's number. MAGI-2 generates new audio.

You can also use H3 tags such as `<Picture 1>`, `<Video 1>` and `<Audio 1>`. Each kind starts at 1.

Use up to 50 images, three videos and three separate audio clips. Each video or audio clip must last 2 to 30 seconds. Videos can total 60 seconds and separate audio another 60 seconds. Longer references increase attention time and memory use.

MAGI-2 Full includes a separate Qwen3.5-27B INT8 ConvRot vision encoder (467 MB). It runs on the GPU before text encoding only for image or video references. A start image alone skips it.

Start with **896×512 at 12.5 fps**. The default 125 frames last 10 seconds. For a shorter test use 65 frames (5.2 seconds). The maximum is **30 seconds** (375 frames at 12.5 fps or 750 at 25 fps). Choosing 1280×720 or 25 fps raises the cost of each step.

**Sampler / Scheduler** defaults to **Euler** with 16 steps. For a faster render, choose **Warped Euler + AB2 Audio (10 Steps)**. It always runs 10 steps, whatever the step slider shows. It uses Euler for video and a second-order update for audio between the first and last steps. Keep Flow Shift at 7 and Steps Skipping off to match the [S4 sampler settings](https://github.com/hibalos/magi2-single-gpu-bench/blob/main/docs/BENCHMARKS.md#L163-L172).

The **DMD2 v3 6 Steps** accelerator profile downloads [Alissonerdx's LoRA](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/main/DISTILL_LORAS.md) for text, start images and references. It selects Euler, strength 1.0 and Flow Shift 7. Use 8 steps for QTIP-1.5-Mix or for finer detail. Keep Steps Skipping off.

For a separate 1080p pass, use the default 10-second, 12.5 fps clip as the Control Video in **MAGI-2 Refiner**. Use the same prompt and keep the original soundtrack.

**Steps Skipping** is off by default. Experimental **Taylor Prediction** estimates both video and audio on alternate steps after warmup. First Order uses the last two full evaluations. Second Order uses three and can amplify errors. The last step always runs in full. Start with First Order and increase the starting percentage if motion or sound deteriorates.

""" + FULL_WEIGHTS

FULL_PROMPT = """Describe what is visible, how it moves and what the viewer hears. Give dialogue in quotation marks and say who speaks. With a start image, focus on what changes next.

The optional **Prompt Enhancer** offers two formats for **Text to Video** and **Start Image to Video**.

- **Timed JSON** asks for a structured caption with shot timings, actions, dialogue and sound cues. Use it to plan several shots or assign lines to speakers.
- **Plain Text** asks for one paragraph describing the action, camera and sound. Use it for a simpler scene or an easy-to-edit prompt.

Choose **References to Video** for image, video or audio references, even when you also have a start image. It writes plain text using numbered references. Describe how to use each video or audio clip. The enhancer receives their numbers but cannot watch or hear them.

Click **Enhance Prompt** to inspect the result before generating. WanGP converts recognized SandAI JSON captions to Markdown for MAGI-2. To use a finished caption, paste it with enhancement disabled. For multiline JSON select **All the Lines are Part of the Same Prompt**.

With a portrait, a movement video and a voice clip, try “The woman in ref_1 walks across the station with the measured stride in ref_2. She looks at the clock and says ‘Right on time’ in the voice of ref_3.” Count all images before videos, followed by separate audio clips.

Alternatively, use `<Picture 1>`, `<Video 1>` and `<Audio 1>` for the first reference of each kind.

Example — A close shot of a white ceramic cup on a café counter. A barista pours coffee, then slides the cup toward the camera. We hear liquid splashing, the scrape of the saucer and a quiet “Here you go.”"""

FULL_DEEPY_INFOS = """MAGI-2 Full produces video with stereo audio from prompt, optionally image_start (image_prompt_type S). Maximum output duration is 30 seconds. Use video_length="30s" for 375 frames at 12.5 fps (default) or 750 with force_fps="25". The default length is 125 frames (10 s). Use resolution 896x512 or 1280x720, sample_solver euler, num_inference_steps 16, flow_shift 7. No CFG or negative prompt. Model magi2_full (Q4) follows the Q4 preference in Performance. For a single generation use overrides="transformer_quantization='nvfp4'" (272 GB plus 1.13 GB of calibrated scales), 'w4a8' (W4A8 ConvRot, 275 GB plus 1.15 GB of calibrated scales) or 'w4a4' (INT4 ConvRot, 245 GB plus 566 MB of calibrated scales). With compatible kernels the INT4 checkpoint uses 8-bit activations on RTX 50 series GPUs and W4A4 on other supported NVIDIA GPUs. Q4 Activations defaults to More precise (two terms). Faster (config="activation_precision=fast") uses one term for NVFP4 and W4A4. This choice leaves 8-bit activations unchanged. Choose magi2_full_q2 for QTIP 2-bit (137 GB) or magi2_full_q1_5 for QTIP-1.5-Mix (113 GB). All three models share profiles and LoRAs. Streaming from disk can be slow.

For general references set video_prompt_type I with image_refs (up to 50), KI to use the first image's aspect ratio. Add V-U, V+-U or V+*-U for one, two or three videos in video_guide, video_guide2 and video_guide3. Set audio_prompt_type A, AB or ABD for one, two or three separate audio clips in audio_guide, audio_guide2 and audio_guide3, or K for the videos' own soundtracks. Each clip must last 2 to 30 s, with a 60 s total per kind. For example IV-U with A accepts images, one video and one audio clip. Name them in the prompt as ref_1, ref_2, etc., images first, videos next and standalone audio last. Soundtracks share video numbers. image_start never takes a number.

For I and KI, image_refs_relative_size=0 (Auto) uses MAGI-2's original image sizes. Values from 1 to 400 set each still's pixel budget as a percentage of one output frame. Reference videos guide appearance or motion without frame alignment. Each video frame uses at most the output frame's pixel count, 896 × 513 pixels in area and its own source area, sampled at 12.5 fps.

For a faster render use sample_solver euler_ab2_10, num_inference_steps 10, flow_shift 7 and skip_steps_cache_type empty. This sampler fixes the count at 10 and keeps the requested clip duration.

Leave skip_steps_cache_type empty by default. Experimental taylor_1 (first order) and taylor_2 (second order) predict video and audio on alternate steps after skip_steps_start_step_perc (default 25). Both can reduce quality. The final step runs in full."""

FULL_DEEPY_PROMPT = """Use natural language for the action, camera and corresponding sound. Quote dialogue and name the speaker. If using a first frame, describe what happens next. Use ref_1, ref_2, etc. in order of images, videos, then separate audio. Describe each role explicitly, e.g. “The man from ref_1 walks like the dancer in ref_2 and speaks in the voice of ref_3.”

Leave prompt_enhancer off unless requested. For text to video, use T for timed JSON or T2 for plain text. With a start image, use TI for timed JSON or TI2 for plain text. For references with or without a start image, use TI1 for plain text with numbered references. Explain the desired video and audio cues in words. The enhancer receives only still images and reference labels."""


MAGI2_INFOS = """### What it makes
MAGI-2 Preview generates a **10 second clip with its soundtrack** (speech, ambience, effects) in one pass, from a text prompt and optionally an image.

### Inputs
- **Text prompt**: describes the scene, the action over the 10 seconds and what is heard. Long, structured descriptions work best (see the prompt help).
- **Start image** (optional): a reference picture the clip starts from. It is kept whole (letterboxed, never cropped), so it works best when its aspect matches the output.

### Duration and resolution
- Clips are always 10 seconds: it is the only length the model was trained on.
- The preview stage generates at 896x512 (or 512x896) and plays at 12.5 fps.

### Guidance
- **Guidance** (5 by default) steers the video toward the prompt, **Audio Guidance** (7 by default) the soundtrack.
- 100 steps is the released setting; fewer steps are faster and softer.

### Limits
- This is a very large model (114B parameters): expect long generations, a large RAM footprint and long first loads.
"""

MAGI2_PROMPT_INFOS = """MAGI-2 was trained on structured captions. A plain sentence gives a clip, but its people, its timing and above all its speech follow the prompt much better in the caption layout the model knows: with a free-form prompt, quoted lines are often not spoken at all (you may hear a scream or a murmur instead).

### The easy way: the prompt enhancer
Turn on the prompt enhancer and pick **A MAGI-2 Caption with Timed Dialogue**: it rewrites your idea into the model's caption, with every person described and every spoken line timed and assigned to its speaker. The **Structured JSON Caption** choices use SandAI's own, much longer instructions: they need a large LLM (a remote one).

### Writing the caption yourself
```
context: domestic drama in a sunlit family kitchen
A teenage girl and her father argue across a kitchen island in morning light. Static camera, soft window light, moderate depth of field.
aesthetics: style=realistic cinematic drama; mood=tense; color=warm natural tones
audio: language=English; speakers=<subject 1>,<subject 2>; ambience=quiet kitchen room tone
subjects:
 - <subject 1> | teenage girl, the daughter (right of the island; facing left) :: gender=female; age_group=teenager; clothing=grey hoodie
 - <subject 2> | middle-aged man, the father (left of the island; facing right) :: gender=male; age_group=middle-aged; clothing=white shirt
timeline:
 - 00:00.0-00:05.0 medium shot of <subject 1>, frustrated, speaking to <subject 2>
   - dialogue <subject 1>: You never listen. (00:01.0-00:02.5)
 - 00:05.0-00:10.0 reverse shot of <subject 2>, who answers softly
   - dialogue <subject 2>: I'm listening now. (00:06.0-00:07.5)
```
- Name people `<subject 1>`, `<subject 2>`... and give each one gender, age and clothing, so that the right person speaks.
- Each spoken line is its own `dialogue` entry with its speaker and its time; keep lines short (about 2.5 words per second).
- Cover exactly 00:00.0 to 00:10.0 in 2 to 5 segments, one clear action each.
- JSON captions in SandAI's format (`global_layer` / `dynamic_layer`) are accepted too."""

MAGI2_DEEPY_INFOS = """MAGI-2 Preview (model_type magi2): text or image (image_prompt_type "S", image_start) to a 10 s video with a generated soundtrack.
- Fixed length: video_length 125 frames at 12.5 fps (10 s); do not change it.
- resolution: 896x512 or 512x896 (the trained preview size).
- guidance_scale 5 (video), audio_guidance_scale 7 (audio), num_inference_steps 100, flow_shift 7, sample_solver "unipc".
- Very large (114B MoE): slow, needs much RAM; one clip per call."""

MAGI2_DEEPY_PROMPT_INFOS = """Speech is generated only from dialogue entries of the model's caption layout; free-form prompts often lose it. Use prompt_enhancer "T" ("TI" with image_start) to compile the caption, or write it directly:
context: <genre, setting>
<one paragraph: the 10 s in present tense, camera, light>
aesthetics: style=...; mood=...; color=...
audio: language=English; speakers=<subject 1>,<subject 2>; ambience=<background sound>
subjects:
 - <subject 1> | <who> (<position>; <facing>) :: gender=...; age_group=...; clothing=...
timeline:
 - 00:00.0-00:04.0 <shot and action>
   - dialogue <subject 1>: <exact words> (00:00.5-00:02.5)
   - action <subject 1>: <action>; <interaction>; <expression>
Segments cover 00:00.0-00:10.0 (2-5); each speaker is a subject with gender/age/clothing. "T1"/"TI1" produce SandAI's JSON caption (large remote LLMs only)."""

MAGI2_REFINER_INFOS = """### What it makes
MAGI-2 Refiner takes a **MAGI-2 Preview** or **MAGI-2 Full** video to **1080p at 25 fps**. Generate several clips and refine the one you like.

### Inputs
- For **Control Video**, choose a 10-second clip at 12.5 fps (125 frames). WanGP resizes the input once to the size the refiner was trained on (896×512 for a 1920×1088 output) and keeps the original soundtrack.
- **Text prompt**: use the prompt of the preview (you can load it from the preview's settings). The refiner follows it while it adds detail and the in-between frames.

### Settings
- 5 steps, guidance 2 and shift 5 are the released refiner settings, as the 1080p model uses them.
- The output is always 10 seconds at 25 fps. The resolution you choose is a size budget: the output keeps the preview's aspect ratio (an 832x480 preview refined at 1920x1088 gives 1904x1104). 1080p gives the most detail; 720p is faster.

### Limits
- The preview video is encoded again before refining: the result follows the preview closely but not bit for bit as the 1080p model's own refiner pass would. Previews made at 896x512 (512x896 portrait) lose the least.
- Expect several minutes per clip at 1080p.
"""

MAGI2_REFINER_DEEPY_INFOS = """MAGI-2 Refiner 1080p (model_type magi2_refiner): a MAGI-2 Preview video (video_guide with video_prompt_type "V": the 10 s, 12.5 fps preview file; audio_prompt_type "K" keeps its soundtrack) and its prompt to the 1080p, 25 fps clip; the preview's soundtrack is kept.
- video_length 249 frames at 25 fps (fixed). resolution is a pixel budget: the output keeps the preview's aspect ratio (1920x1088 default; 1280x720 for a faster pass).
- num_inference_steps 5, guidance_scale 2, flow_shift 5 (the released refiner settings); sample_solver "unipc".
- No start image, no audio generation. Also accepts a 125-frame MAGI-2 Full clip at 12.5 fps."""

MAGI2_REFINER_DEEPY_PROMPT_INFOS = """Give the prompt that generated the preview video (the same text): the refiner works the preview toward it."""

MAGI2_DECODER_INFOS = """Which decoder turns the generated video into frames (MAGI-2 Preview, 1080p and Refiner).
- **Wan 2.2 VAE** (default): the VAE's own decoder. Highest quality: clean skin and fine textures.
- **Turbo**: SandAI's distilled decoder, about twice as fast at 1080p and lighter on VRAM, but it adds a faint crosshatch on smooth areas such as skin.
Encoding (start images, the refiner's Control Video) always uses the Wan 2.2 VAE."""
