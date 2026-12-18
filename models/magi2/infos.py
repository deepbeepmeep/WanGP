# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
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
MAGI-2 Refiner turns a **MAGI-2 Preview video** into the **1080p, 25 fps** version, as the 1080p model does after its preview: generate previews quickly, keep the one you like, then refine only that one.

### Inputs
- **Control Video**: a 10 second video made by MAGI-2 Preview (12.5 fps). It is read at its own size and brought once to the preview size the refiner was trained on (896x512 for a 1920x1088 output), whatever the preview's own size; its soundtrack is kept as the output's.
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
- No start image, no audio generation. Use it after choosing a preview, instead of generating with magi2_1080p."""

MAGI2_REFINER_DEEPY_PROMPT_INFOS = """Give the prompt that generated the preview video (the same text): the refiner works the preview toward it."""

MAGI2_DECODER_INFOS = """Which decoder turns the generated video into frames (MAGI-2 Preview, 1080p and Refiner).
- **Wan 2.2 VAE** (default): the VAE's own decoder. Highest quality: clean skin and fine textures.
- **Turbo**: SandAI's distilled decoder, about twice as fast at 1080p and lighter on VRAM, but it adds a faint crosshatch on smooth areas such as skin.
Encoding (start images, the refiner's Control Video) always uses the Wan 2.2 VAE."""
