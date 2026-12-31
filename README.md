# WanGP

-----
<p align="center">
<b>WanGP by DeepBeepMeep: The Best Open-Source Generative Models, Accessible to the GPU Poor</b>
</p>

WanGP is a one-stop super app for open-source generative models: create videos, images, music, speech and 3D assets, then step inside interactive worlds. Run supported models locally with as little as **4 GB of VRAM and 8 GB of RAM**. Use the browser interface or the web app on your phone, or let the built-in **Deepy Prime agent** or an external **MCP agent** turn your ideas into finished creations.

## Highlights

| Modality | Supported models |
| --- | --- |
| **Video** | **Wan 2.1/2.2** and derived models, **MiniMax H3** (including **pi-H3** and **Viggle**), **LTX-2/2.3/2.5**, **Hunyuan Video 1/1.5**, **LongCat Video / Avatar**, **Kandinsky 5/6**, **LTX Video**, **MAGI-2**, **MAGI-Human** |
| **Image** | **Fibo 2.0**, **FLUX 1/2** and derived models, **FLUX.3 Klein**, **MOSS Image / Edit**, **Krea 2**, **Qwen Image / Edit / Layered**, **Qwen Image 2.1**, **Z-Image**, **SenseNova U1.5/U1.6**, **Ideogram 4 / 4.6**, **HiDream O1**, **Ming Image 0.1/0.2 Design / Design-Layer**, **MiniMax H3-Image / P-H3-Image** |
| **Speech / TTS** | **Fish Audio Drama 3**, **MOSS-TTS v1.5**, **Qwen3 TTS**, **MiniMax H3 Voice Clone**, **OmniVoice**, **Index TTS 2/2.5**, **KugelAudio**, **Chatterbox**, **ZONOS3 Mini**, **AuK / AuK Flash**, **dots.tts Edit 1.1 / MeanFlow**, **DramaBox Audio**, **Scenema Audio** |
| **Music / sound effects** | **[ACE Music](https://acemusic.ai) V1 Flash**, **ACE-Step 1.0/1.5/XL**, **HeartMuLa**, **YuE2**, **MiniMax Music 3**, **Stable Audio 3** |
| **Transcription** | **Nemotron 3.5 Transcribe** |
| **3D assets** | **Hunyuan3D 2.1**, **TRELLIS.2**, **TripoSG**, **TripoSplat / Idol**, **Pixal3D**, **PartCrafter**, **GeoSAM2**, **Hi3D**, **SUPRA-Tex**, **AnimateAnyMesh**, **Qwen3.5 GLB 3D Coder** |
| **3D reconstruction** | **WorldMirror 2.0**, **LingBot-Map 2**, **MapAnything**, **Depth Anything 3 Points**, **MoGe-2** |
| **Interactive worlds** | **Hy-Nomas 8B**, **EVOKE Turbo 14B**, **pi-H3 World 20B**, **SolarWM**, **ABot-World**. Explore with keyboard controls and save your journey. |

### Ready-to-Use WanGP Apps

#### [Media Flow](docs/MEDIA_FLOW.md)

- **Improve existing media**: restore, upscale, smooth or outpaint images and videos, individually or in whole folders.
- **Long videos, low memory**: process footage in chunks, preserve the original soundtrack, and stop and resume without starting over.

#### [Showrunner](docs/SHOWRUNNER.md)

- **From idea to finished production**: create a music video, short film, ad, trailer or illustrated story.
- **Let Deepy handle production**: it plans shots, generates and checks takes, and assembles the edit, so you can focus on direction.
- **Keep creative control**: review the storyboard, choose takes, adjust the timeline and request changes in chat before exporting.

### Deepy Prime — your 100% Local Agent

- **Powered by leading LLMs**: choose Deepy's brain from **Qwen4 35B-A3B**, **Qwen3.8 27B / Flash-Next** and **Inkling 2 Mini**.
- **Huge models, one consumer PC**: a powerful local LLM and a large generation model usually cannot fit together in a consumer GPU's VRAM. WanGP's advanced memory management makes the most of RAM and VRAM to run both on the same PC, with fast switching between Deepy and your generation models.
- **A local creative assistant**: plan and run image, video, speech, music, 3D and world generation, inspect the results, and refine them in chat.
- **More context in the same VRAM**: the **Q4 KV cache** fits roughly four times as much conversation context within the same memory budget.
- **Research and find resources**: optional web search finds facts and visual references; Deepy can also find compatible LoRAs on Hugging Face and Civitai. Web access is off by default; Civitai downloads need your API key.
- **Create with Python and Media Flow**: make exact lettering, charts, subtitles and procedural 3D props; automate batches and restore, upscale or smooth long videos while preserving their audio.
- **Deepy Apps — development preview**: ask Deepy to build games, interactive stories, music toys and explorable 3D scenes using generated assets. Play them in WanGP, keep progress, share `.wgpapp` files and continue improving them in later chats.  

[Meet Deepy](https://wangp.ai/deepy/) · [Try 10 generated apps](https://wangp.ai/deepy/apps/) · [World Models demos and exploration guide](https://wangp.ai/worlds/)

### Run More Models on More Hardware

- **Low VRAM requirements**: run select models with as little as **4 GB of VRAM**.
- **Older NVIDIA GPU support**: use GTX 10XX, RTX 20XX, and newer cards.
- **AMD GPU support**: run on RDNA 4, 3, 3.5, and 2 hardware; see the Installation section below.
- **Fast performance on newer GPUs**: take advantage of specialized acceleration kernels.
- **Full web interface**: generate, manage, and reuse outputs from an easy browser UI.
- **LoRA customization**: adapt models with compatible LoRAs, including those stored in another app.
- **Quantized checkpoints**: use INT8, FP8, GGUF, NVFP4 and Nunchaku models.
- **Architecture-aware downloads**: automatically fetch the model files suited to your hardware.
- **Finetunes**: add your own fine-tuned models and checkpoints, or download them from Hugging Face or Civitai.
- **Generation queue**: line up videos, images, and audio jobs, then come back later.
- **Headless mode**: launch batches from the command line for images, videos, and audio.
- **WanGP API**: add generative capabilities to your own apps.
- **MCP interface**: external agents can access WanGP's features, with their activity visible in the web interface.

### Built-In Creation Tools

- **Video, image, audio, 3D and Worlds galleries**: browse generations, inspect 3D assets, explore worlds and reuse outputs as new inputs.
- **Reusable settings**: extract settings from any generation, create templates, and share them.
- **Per-model prompt enhancer**: improve prompts with model-specific syntax and expectations.
- **Input preparation tools**: use the mask editor, background remover, pose/depth/flow extractors and speaker diarization.
- **Offline workflows**: keep generation and Deepy local; use `--offline` to require already-downloaded files and prevent automatic downloads.
- **Image and video upscaling**: enlarge outputs with **DLSS 5**, **FlashVSR / FlashVSR+ Turbo**, **RelayVSR**, **SeedVR2**, **PiD**, **Chain-of-Zoom**, **Kandinsky ImageSR 2.0**, **LTX 2.3/2.5** and **Lanczos**.
- **Frame interpolation**: smooth motion with **RIFE** or **DLSS Frame Generation**.
- **Visual refinement**: restore detail with **LTX 2.5 Detail Refiner**, improve faces with **H3 Face Refiner** or **TaoMate-FVSR**, and add **Film Grain**.
- **VAE upscaling**: combine decoding and enlargement during supported **Wan**, **Qwen**, **Krea** and **MiniMax H3** generations.
- **SVG vectorization**: turn images into editable vector drawings with **Unlimited-SVG Vectorizer**.
- **Audio postprocessing**: generate soundtracks with **MMAudio** or **PrismAudio**, replace voices with **SeedVC**, remove music, background noise or vocals, or attach your own soundtrack.
- **3D postprocessing**: refine meshes with **Hi3D** and texture them with **Hunyuan3D 2.1 Paint**, **SUPRA-Tex**, **Pixal3D** or **TRELLIS.2**.
- **Ready-to-use plugins**: Gallery Browser, Motion Designer, Models/Checkpoints Manager, Civitai browser and downloader, and more.

**Get help from the WanGP community and share your best creations on Discord:** https://discord.gg/g7efUW9jGV

**Follow DeepBeepMeep on Twitter/X for the latest news:** https://x.com/deepbeepmeep

**Official WanGP website:** https://wangp.ai/

> [!IMPORTANT]
> **WanGP is free to use locally, at home or at work.** The official project will never ask you to pay a license fee, subscription, or donation to run WanGP on your own computer (see the license for terms). If you like WanGP, a ⭐ [star on GitHub](https://github.com/deepbeepmeep/WanGP) is always appreciated: it helps others find the project.
>
> **Use only the official GitHub repository or wangp.ai / wan2gp.ai websites. WanGP is not affiliated to any other third-party service using the WanGP/Wan2GP names**, unless explicitly stated here.


## 📋 Table of Contents

- [🚀 Quick Start](#-quick-start)
- [📦 Installation](#-installation)
- [🎯 Usage](#-usage)
- [📚 Documentation](#-documentation)
- [🔗 Related Projects](#-related-projects)


## 🔥 Latest Updates
## 31st of December 2026: WanGP v24.20 - Eve of a New Era

### New Models

- **MAGI-2 Full 482B**: this big baby (482B parameters!) generates **30-second videos with synchronized stereo sound** from text, a start image or image, video and audio references, using **12 GB of VRAM**, or **8 GB with a speed penalty**. WanGP's unique VRAM optimisations keep memory usage under control and your GPU busy while your PC reads the huge MAGI-2 checkpoint.

  Pick **Q4** for NVFP4, W4A8 ConvRot or INT4 ConvRot (**around 250 GB**), or shrink downloads to **as little as 113 GB** and reduce disk reads with **QTIP Q2**.

  Start with **16 steps**, accelerate with **Warped Euler + AB2 Audio (10 Steps)**, or use the **DMD2 v3 6 Steps** LoRA profile; choose 8 steps with that profile for Q1.5 or finer detail.

  **WanGP Bonus**: calibrated scales improve the precision of widely available Q4 checkpoints for only about **0.5% extra storage**.

  **Q4 Activations** offers a **Faster** option that can deliver a **10–20% speedup** at the cost of some precision.

- **Vidu S3 Live VTuber — Become Your Character**: bring a portrait to life with **your webcam, voice and gestures**, or a recorded performance. **Auto Alignment** fits your pose to the portrait, even in close-up. WanGP adds **Lower Latency**, live directions and compatible **DLSS upscaling/frame generation**. Start with **Q4 at 480p** and **VRAM Preload**.

- **Mundus — Step Inside Your Ideas**: turn a description, up to **four photos** or a **360° panorama** into a 3D Gaussian splat world. Build a scene in **8 steps with Fast**, or choose **Dev** and **Recover Hidden Surfaces** to fill gaps with up to eight camera moves before saving. **Walk through it with WASD**, look around and return later.

### Performance

- **Sage3 GP Upgrade**:  Sage3 (RTX50xx only, sorry) gets a 60% speed boost and a slight precision improvement at the same time.

### Deepy

- **Put Your Documents to Work**: drop scripts, PDFs, Office files or notes into **Deepy Prime**. Give **Showrunner** a shot list or discuss a document with **Soulmancer** characters. Preview text and keep originals with saved or exported sessions. Up to **50 MiB per file**. [Guide](docs/DEEPY.md#attach-documents-in-deepy-prime).

- **Your Creative History, in One Place**: search chats from **Prime, Deepy Jobs, Showrunner, Soulmancer and WanDini** while a render runs. Browse conversations, media and files; reuse assets in your current draft or jump back to the original project. Archive, restore or resume personal sessions. [History](docs/DEEPY.md#browse-and-manage-saved-prime-sessions).

### Soulmancer

- **Less Waiting, More Conversation**: **Speculative Replies** can prepare an answer while you pause, including speech and video when resources allow. Keep talking and the draft is discarded. Enabled by default with local Deepy, live transcription and automatic microphone modes; uses extra GPU work during pauses. [Settings](docs/SOULMANCER.md#settings).

- **Keep Your Whole Portrait**: solo conversations fit the video to your photo, extending edges where needed. Groups share a frame size; similar portrait proportions work best.


## 27th of December 2026: WanGP v24.10 - Leftovers...

### New Models

- **Loxi-Edit 1.3B**: replace a performer in a video or live camera feed with the character in a reference photo. Keep one person's head, shoulders and upper body in view. **Tiny VAE** is the default for faster input and output; choose the original **Wan 2.1** codecs for more faithful motion and detail. Available in **BF16, INT8 ConvRot and Q4**, with a **Realtime Tiny VAE** preset and a Q4 **Close-Up Camera (W4A8)** preset for tight framing that leaves the original face visible.

- **LiveVAE for H3 and Wan 2.2**: choose **LiveVAE INT8 ConvRot** in **Video VAE** for faster encoding and decoding on supported **MiniMax H3** models and **Wan 2.2 5B, Lucy Edit and Kiwi Edit**. The Wan models also offer the original encoder with the LiveVAE decoder to preserve reference conditioning. Fine textures and motion can differ from the original VAE.

### Soulmancer

- **Direct the Performance**: ask a character to wave while speaking, bow before answering, or perform a short silent sequence. Deepy can direct up to **six movements per line**, lasting up to **15 seconds** in total. Live conversations stay in close-up, and characters keep their outfits and settings until you or the story changes them. You can interrupt actions just like speech. [Actions and appearance](docs/SOULMANCER.md#showing-things-to-the-characters).

### Quality of Life

- **Q4 Autoselect**: **Loxi-Edit, WearAct, Vidu S3 Editing Mini and Vidu S3 Avatar Mini** now offer a single **Q4** model choice. **Configuration > Performance > Q4 Transformer Preference** selects the format: **Auto** prefers **W4A4** on Turing GPUs with Tensor Cores, Ampere and Ada, or **NVFP4** on Blackwell. Choose **W4A8** for more accurate quantization at a slight speed cost. Soulmancer's Q4 choices follow the same preference within their available formats. Install **WGPKernels 1.9.0** for W4A4 acceleration. [Q4 settings](docs/SETTINGS.md#choosing-q4-transformer-weights).

- **Online / Offline Switch**: enable **Configuration > General > Show Online / Offline Switch** to control new model and asset downloads from the app bar. The switch applies to every window of the running server until restart. Starting with **`--offline`** locks it to Offline. [Offline mode](docs/CLI.md#offline-mode).

- **Postprocessor Filters**: choose which interpolation, upscaling, visual refinement, audio and 3D tools appear under **Configuration > Models > Selectable Postprocessors**. Their menus and Extension settings follow your selection; leave a category empty to show all compatible tools. Click **i** to compare processors. Saved settings can still restore a hidden processor for that form. [Model and processor selection](docs/MODELS.md#model-switching-and-custom-models).

- **Check Disk Space Before Downloading**: WanGP checks the combined size of missing model files on each destination drive before starting a download batch. If space is short, it reports how much to free. Servers that do not report every file size get a warning and a check of the known sizes.

### Deepy

- **Control Deepy's Downloads**: **Ask Deepy > Settings > Templates Settings used by Tools > Allow Model Downloads** offers **All Models**, **My Selection and Default Templates**, or **No Downloads**. Installed models remain available in every mode. The policy covers Prime, Zero and Showrunner generation jobs; manual generation keeps its own behavior. Offline mode temporarily enforces No Downloads. Prime also prefers an installed model when other selection criteria tie. [Download policy](docs/DEEPY.md#allow-model-downloads).

## 24th of December 2026: WanGP v24.00 - Goodies Time !

- **Christmas Theme**: snow settles on buttons and menus while WanGP is idle; click to shake it loose. Trees and a snowman join the app bar, and snowfall pauses during generation. Hover over the trees to switch the snow off, or choose **Off / Always** in **Configuration > General > Christmas Decorations**. 

### WanDini (new App!)

- **A New Image Editor**: work on several pictures in tabs, arrange layers, add editable text and copy subjects between images. Projects autosave, with named versions and task history. Export a transparent **PNG**, send the composition to WanGP's gallery, or save an editable **project ZIP**. [WanDini guide](docs/WANDINI.md).

- **Pick, Move and Repair**: click or name a person or object with **SAM 3.1**, lift it onto its own layer and automatically rebuild the background. Move, resize (upsample!), rotate or remove subjects, separate several at once, or split an entire design with **Ming** or **Qwen Image Layered**.

- **Generate and Refine**: paint a repair mask, describe an edit, generate a new object where you draw a circle, or expand the canvas. Compare up to **four choices** and try lower-resolution drafts. Enlarging a subject can automatically upscale it; the whole canvas can also be upscaled or used to generate SVG, textured 3D or video.

- **Turn Objects in 3D**: turn a cutout into a textured mesh, rotate and tilt it inside the picture, then export its posed **GLB**. **Quick 3D** offers a simpler photo relief for modest turns. The background can be repaired as you reposition the object. [3D posing](docs/WANDINI.md#turn-a-cutout-in-3d).

- **Edit with Deepy**: ask Prime to **Suggest** changes for you to review, or **Execute on draft** to perform a sequence of edits with visual checks after each step. Keep the finished draft as one undoable change or cancel it. The editor also works with Deepy switched off. [Deepy editing](docs/WANDINI.md#suggest-or-execute-edits-with-deepy).

### Showrunner

- **Production Cleanup**: **Clean up…** in a production's **…** menu removes unused takes, test renders and replaced media, showing the file count and size first. Files needed by the current edit, cast, media bin and saved versions stay. Removed files go to the trash; empty it to reclaim disk space. Cleanup resets earlier undo history. [Cleanup guide](docs/SHOWRUNNER.md#where-productions-are-kept).

- **Cast Library**: save recurring people, places and things with their pictures, looks, voices and LoRAs, then reuse them across productions. Save one member or the whole cast, import from another production, and share or back up casts as ZIPs. [Cast guide](docs/SHOWRUNNER.md#the-cast).

- **Illustrated Ideas**: ask for **three alternatives** to a character's look, a place or a shot, each with a concept picture. Choose **Use this** to apply one; the previous picture is kept. For a shot, the showrunner rewrites its prompt before the next render.

- **Timeline and Export Tools**: take **snapshots** for start/end images, references or cast pictures. Mark **In / Out** and export just that section with **Part**, including its transitions, sound, text and subtitles. **Frame** on the Deliver page crops the export to cinema, square or portrait formats without generating new shots; the crop is centered. [Timeline guide](docs/SHOWRUNNER.md#the-timeline).

- **Use the Video Generator**: open a shot in WanGP's **Video Generator** with its model, prompt and inputs ready to edit, then bring your chosen result back as a take with **From WanGP…**. Available from Showrunner's tab in WanGP.

- **Review Takes Yourself**: enable **I check the takes myself** alongside review before assembly to skip the showrunner's inspection of every take. Approve the results or mark them for a redo; it retries only the ones you marked.

- **Shot Shortcuts and Browsing**: **Duplicate without its prompt** copies a shot's setup for a new scene. Step between shots with the inspector arrows, resize cast cards and zoom their pictures. Take details show generation time, and completed showrunner tasks report their total duration.

- **Start a New Conversation**: clear the showrunner's conversation while keeping the brief, cast, shots, takes, versions and production media. Useful when old requests keep resurfacing or the chat grows too long. Keep lasting instructions in the brief or shot notes. [Conversation guide](docs/SHOWRUNNER.md#talking-to-the-showrunner).

### Soulmancer

- **Soulmancer Audio Only**: talk with one character or a group without loading the avatar model. Voice-reactive rings replace the video, reducing memory use and the wait for replies. Switch between voice and video within the same conversation; replays and exports still work. Studio keeps video. [Soulmancer guide](docs/SOULMANCER.md#audio-only).

- **Faster Voice Input**: **NVIDIA Unified ASR** joins the microphone options for Deepy, prompts and Soulmancer, covering **25 European languages**. **Auto** selects it for supported languages and Whisper for the others. In Soulmancer, with an NVIDIA or AMD GPU, your words appear while you speak and replies can start sooner. Choose the **Live Voice Model** in **Configuration > Extensions > Speech Recognition**.

### Quality of Life

- **Keep Your Queue After a Crash**: choose **Configuration > General > Save the Queue > Task by Task** to save tasks as they are queued. Pending tasks return after a crash or restart; an interrupted task starts again from the beginning. Launch with **`--paused`** to rearrange the recovered queue before it runs. [Queue recovery](docs/TROUBLESHOOTING.md#the-queue-was-lost-after-a-crash).

- **CUDA Graphs Replace PyTorch Compilation**: the deprecated compilation option is removed; saved selections and **`--compile`** now use **CUDA Graphs**. New Cuda Graphs are much faster to compile, faster to execute, ... 

- **Magic Mask Upgraded**: say bye bye to Mask Generator, all you need is now in new Magic Mask: keywords selection, point & click selection, and as a bonus it is x3 faster [Magic Mask](docs/PROCESSING.md#magic-mask).

- **Magic Object Picker**: use the wand on a **Reference Image** to keep just the subjects you want. Reopen the picker to adjust the selection or restore the original. 


### Deepy

- **Deepy Jobs and Publications**: ask Deepy Prime to publish a report, or schedule one-off and recurring work such as morning digests of the internet news, a review of the latest LoRAs published on CivitAI. Choose each job's permissions and whether it waits for idle time, runs between queued tasks or interrupts a generation. Open **Deepy Jobs** with **Alt+J** to manage schedules, read, search and pin documents, download **PDFs** or **ZIPs with attachments**, and receive optional completion notifications. Scheduled jobs require WanGP to stay running with its main web interface. [Jobs and publications guide](docs/DEEPY.md#publications-prime).

- **Deepy Queue Controls**: while a generation runs, ask Prime to make something **next**, add it **at the end**, or **replace** the current job. It can reorder waiting tasks, report progress, warn about overdue jobs and continue a request when its queued media are ready: “make a picture, then animate it.” New work requested during a summon now defaults to running next, preserving the paused generation. [Queue controls](docs/DEEPY.md#prime-queue-controls-and-reports).


### New Models

- **ActionMesh V2**: transfer the motion of a **Control Video** to a **rigged, animated 3D mesh**. Supply your own mesh to keep its textures, or let WanGP build one from the first frame. A **3D Refiner** and a **Texturer** can also add detail and paint the mesh before it is animated. Use a steady camera and one fully visible subject; an input mesh should match its starting pose. [3D models](docs/MODELS.md#refine-split-and-animate-existing-meshes).

- **Kandinsky ImageSR 2.0 Flash**: a lighter image enhancer with about **half the weights**, **×2 / ×4** upscaling and a new **×1** option to improve an image at its original size. Available in post-processing and Media Flow. Flash processes the whole picture at once; the regular tiled ImageSR remains the better choice for very large outputs on a small GPU. [Upsampler guide](docs/SPATIAL_UPSAMPLERS.md#kandinsky-sr-20).

- **SAM 3D Objects**: reconstruct selected objects and clothed people from one photo, keeping them as separate parts in a **3D scene** with estimated positions and sizes. Select subjects with **Magic Object Picker**, then choose a quick **Scene Layout** or a colored **Detailed Mesh**. Deepy Prime can move, rotate, resize, extract or remove individual parts. Placement and hidden surfaces are estimates. [Scene reconstruction](docs/MODELS.md#reconstruct-selected-objects-from-one-photo).

- **SAM 3D Body**: recover posed human meshes from a photo of one person or a group, with optional hand refinement. Choose **DINOv3** or the smaller, faster **ViT-H** backbone. Save a static **GLB** and pose data with landmarks and joints; body meshes are untextured and omit clothing and hair.


### New Community Plugins

Install them from **Apps & PlugIn Manager**. Many thanks to the following authors:

- **CrossView Warp** by *@GameEnder*: reshoot a video from a new camera angle, static or with keyframed moves, with MiniMax H3 Ref2VA. Showrunner can also use it to reshoot a take.

- **Showrunner Premiere Export** by *@GameEnder*: export a Showrunner edit as an Adobe Premiere Pro project, alone or in a ZIP with its media.

- **Stereo 3D Studio** by *@elliott*: turn pictures and videos into 3D for red / cyan glasses or side-by-side viewers, and move the camera in a 3D preview.

- **Krea 2 Regional LoRA** by *@MR-xBot*: give two or three characters their own LoRAs, prompts and regions in Krea 2 so that their identities stay apart (experimental).

- **SANA-Video 2.5** by *@elliott*: adds NVIDIA's SANA-Video 2.5, text-to-video with synchronized sound.

- **WanGP Studio** by *@Omar92*: start from what you want to make (video, image, audio, speech or 3D) and see only the models that can do it, then link tasks into your own reusable pipelines in a simple node editor.

## 20th of December 2026: WanGP v22.00 - It’s Alive… and Talking!

- **Faster Avatar**: Avatar gets a new name **Soulmancer**. It should run faster on more systems thanks to a new distilled 2 step **PDD** checkpoint, compressed voice weights and video caches, plus **DBM LightVAE** and DLSS shimmer reduction.

- **Soulmancer Studio**: sit in the director's chair with new **Studio** mode. Create productions with up to **eight actors**, three on stage at once. Perform scripts, lip-sync recordings, retake lines or rewind the story. Make quick previews and re-render in **Ultra**. Existing characters and conversations carry over. [Soulmancer guide](docs/SOULMANCER.md).

- **dots.tts Edit 1.1 / MeanFlow**: change words, emotions and pauses in English or Mandarin recordings, or clone a voice. MeanFlow synthesizes speech in **four steps**.

- **More 3D**: **FLiTo** turns one image into meshes or Gaussian splats in one or four steps, with experimental PBR materials and texture transfer. **Direct3D-V3** adds fine geometry to existing meshes at 512, 1024 or 1536 detail levels.

- **TaoMate-RefVSR**: restore video detail from matching reference photos, through an H3 Ref2VA **3 + 2-step** preset or **2× / 3× / 4×** post-processing. Optional tiling lowers memory use.

- **ObsSplat**: upscale video **2× or 4×**, double its frame rate, or do both in one pass. Available in supported live workflows and Late Post Processing.

- **MOSSFET v1 / v2**: optional decoders for **MOSS Image/Edit, FLUX.2 and FLUX.3**, offering different detail and texture rendering. Colors can shift; compare with the original decoder.

- **Deepy on Call**: you can ask Deepy a question or steer the work in the middle of a generation, the gen will pause and resume automatically. 

- **Tidier Workspaces**: browse your gallery while plugins work in theirs, spot active sessions and manage app projects by category. 

- **Less Waiting, Less Memory**: **MMGP 5.3** reuses CUDA graphs across compatible layers to reduce setup and memory overhead.

- **WanGP Manager 0.1.25**: light/dark themes, faster startup, **Update & Start**, release notes and optional startup update checks. Update compatible kernels without duplicating environments, restore older kernels, pin rollback versions and clean up unused environments with disk-space estimates.

## 14th of December 2026: WanGP v21.30 - This ain't Real?

- **pi-H3 Everywhere**: H3 finetunes and many more H3 variants get the DWD treatment: generate frames directly, skipping video VAE decoding. Select *pi-H3 DWD* in your model's configuration options for 2- or 4-step generation, with both 1.5 and 1.0 available. Supported Ref2VA models also offer *DWD UltraFrame*, with *2+1 Fast* and *3+1 Cinema* modes. Select *One Phase* and clear any accelerator profile; DWD loads its own acceleration and sets the sampling schedule automatically.

- **Soulmancer App Optimisations**: conversations should now work with as little as *10 GB of VRAM*, with considerably shorter delays between turns. Update to the latest kernels and DLSS 5 components to get the full speedup: older versions can make the app *up to 4 times slower*. [Soulmancer guide](docs/SOULMANCER.md) · [Kernel installation](docs/INSTALLATION.md) · [DLSS setup](docs/DLSS5.md).

- **WearAct — Real-Time Virtual Try-On**: change outfits in a live camera feed or an existing video, using one garment photo as the reference. Find *WearAct 480p 5B* in the Wan 2.2 video family. Add the garment under *Reference Image*, describe the clothing to replace, then load a video or choose *Start a Realtime Session* and click *Generate*.

  This lightweight model is a good fit for *Memory Profile 1*, even on GPUs with little VRAM. Choose NVFP4 for RTX 50-series cards or W4A8 for RTX 30- and 40-series cards. If playback looks choppy, enable *DLSS Frame Generation* under *Post Processing > Temporal Upsampling* for smoother motion on supported hardware.


## 12th of December 2026: WanGP v21.21 - A Face for Deepy
- **ACE Music V1 Flash**: *new Best Music Generator in town*. Compose directly or guide the performance with a generated ABC score, your own score, or music transcribed from audio. Control tempo, key, meter and target duration, and optionally save the song plan, ABC notation and MIDI alongside the audio.

- **Soulmancer App**: speak or type to an animated character powered by Deepy Prime & Vidu S3, with its own personality, portrait and voice. Chat one-to-one or bring together up to three characters, interrupt them naturally and resume conversations later. They can search the internet when Deepy's web access is enabled, and create images, videos, music and sounds for you to keep in your gallery. WanGP enables Soulmancer by default on GPUs with *10 GB of VRAM or more*. On smaller GPUs, enable it in *Apps & PlugIn Manager*. For real-time animation, *24 GB or more is recommended*. [Soulmancer guide](docs/SOULMANCER.md).

*New in v21.21*: Give custom voices to your own avatars, export them and share them with other users ! also one click export of a conversation with your avatars to show them off.

- **Vidu S3 Avatar**: turn a portrait and a voice recording or song into a talking or singing character, with lip sync, expressions and gestures guided by your prompt. Add up to three reference images for outfits, props or backgrounds, or use *Live Microphone* to animate the character as you speak. Watch the video appear live in the gallery as it is generated.

- **Vidu S3 Edit + Avatar — Live Upsampling**: refine and enlarge your videos with *DLSS 5 Neural Rendering*, with scaling from 1.5× to 3×, and smooth motion with *DLSS Frame Generation* (2× doubles the frame rate). Both apply as the video is generated, improving the live preview and saved video, including live camera edits and microphone-driven avatars. Enable them in *Post Processing* on supported RTX GPUs on Windows. The extra GPU work can reduce real-time performance. [DLSS setup](docs/DLSS5.md).

- **Ideogram v4.6**: generate and edit images in 2, 4 or 8 steps with an experimental community adaptation of the TurboTime LoRA. Start with *TurboTime 4 Steps* for about 2× faster generation than the native 12 steps, with comparable quality. *2 Steps* is about 4× faster, with harsher contrast and less reliable fine details and text; *8 Steps* is the more conservative choice, with a smaller speed gain. Apply *Native 12 Steps (Reset)* to return to the original settings.

- **Grog3D**: build a complete 3D mesh of a room or place from one to sixteen photos, video frames, or a mixture of both. Choose *Textured Mesh (PBR)* for a scene ready to explore in the 3D viewer, or *Geometry Only* for a faster result. Grog3D fills in unseen areas with plausible geometry and textures, so those parts are imagined. Use *Outdoor* for gardens, courtyards and other open scenes. Released for *non-commercial research use*.

- **Kandinsky 6 Pro PDD**: generate 5-second videos with lip-synced speech, music and sound effects in 8 steps. NVIDIA FastGen's distilled 30B Pro runs slightly faster than Pro Distilled, with the same memory needs. *Text prompts only*; use Pro Distilled for a start image.

- **H3 DWD UltraFrame**: the Decoder without Decoder (that is without a VAE) exists now for H3 Ref2VA. At 2 steps, you will generate 5s of 480p in only 4s on a RTX5090 ! Choose *2+1 Fast* or *3+1 Cinema* for finer motion and detail: two or three low-resolution steps, followed by one high-resolution step that delivers frames directly

## 10th of December 2026: WanGP v21.11 - It's Real Time, Baby!

- **Vidu S3 Edit — Realtime Edits**: change your outfit or background live, at *30 fps at 480p on an RTX 5090*, or around 14 fps at 1376×768 with NVFP4 using *WanGP ultra optimized engine*. Guide the makeover with up to two reference images, or edit existing videos while preserving their motion and soundtrack.

  Click the live button under *Control Video*, then *Generate*. *Override Frames Per Second* defaults to *Control Video fps*. Files keep their original frames and timing. Cameras follow their capture rate and skip frames evenly when processing falls behind. Select a fixed rate to resample files or cap the camera rate. For faster live edits, use *LightVAE* and *Memory Profile 1, 3 or 3+*. For better edits, use the *Prompt Enhancer* after starting the camera or loading your video.

- **Ideogram v4.6**: generate and edit images in 12 steps, about *3× faster than v4*, with half the model memory. Use *Magic Prompt* to build structured JSON prompts, or arrange elements visually with the *Prompt Helper*. No curly-brace wrestling required! *Snapback* preserves untouched areas of the main reference image; turn it off for a full restyle.

- **H3 Reference Compression**: up to *2× faster Ref2VA generation* with control videos or reference images. Enable *Compress Control Video and Reference Frames* to skip static and repeated content. Start with *On*; *Strong* can lose detail in busy scenes. Off by default; requires *Step Skipping > No Skipping*.

- **Qwen4 — Reads Faster**: Deepy and Showrunner read long contexts *about 2× faster*, with short follow-up reads *up to nearly 3× faster* once warmed up, when the model fits in VRAM. Gains depend on prompt length and available memory.

## 7th of December 2026: WanGP v21.01 - The Alpha and the Omega

- **Qwen4 35B-A3B — More Brain, Less Waiting**: our fastest and smartest local brain yet powers **Deepy Prime and Showrunner on supported GPUs with at least 8 GB of VRAM**, reaching **600 tokens/s at peak on an RTX 5090** for faster planning, writing and tool calls. Smaller GPUs also use system RAM and the CPU.

  On a fresh installation with an NVIDIA GPU and **8 GB+ VRAM**, WanGP selects a suitable version with a **64K context**, ready for Showrunner; existing settings are preserved. Choose Qwen4 in **Configuration > Deepy / Prompt Enhancer**. **IQ2_XS** trades some precision for speed on **10–16 GB cards**; **Faster CPU Experts** helps **8–12 GB cards**. **Uncensored** defaults to On; disabling it slightly improves speed and precision. Optional **DFlash2** can accelerate code and reasoning, depending on the prompt and available VRAM.

  **Update all your kernels**, including **WGPKernels** and **GGUF kernels**, using **WanGP Manager** for the new speedups and precision fixes. [Deepy setup](docs/DEEPY.md#local-llm-quantization) · [Kernel guide](docs/INSTALLATION.md).

- **Smart Streaming from Disk — Very Low RAM Support**: run checkpoints larger than your system RAM. WanGP keeps reusable weights in RAM and streams the rest from disk, reducing duplicate copies and **out-of-memory failures** while preserving useful cached weights. This puts more models within reach of smaller PCs.

  **MAGI-2's 70 GB checkpoint should now run with only 10 GB of RAM!** Expect significantly slower generation: weights must be read repeatedly, making drive speed crucial. Enough RAM to hold the model still gives the fastest results.

  Available on **Windows and Linux x86-64** in **Configuration > RAM/VRAM Management > Direct Checkpoint Reads**. The default **Auto - Cache First** measures your drive and preserves cached weights when RAM allows, speeding up model switching and restarts. **Auto - Direct First** favors initial loading and reduces duplicate caching, but may reread weights when returning to a model. [Details](docs/CLI.md#direct-checkpoint-reads).

- **AnyFlow 2.0**: **4-step accelerator profiles** for **FLUX.3 Klein Base** images and **MiniMax H3 T2VA / Ref2VA** videos with stereo audio. Apply the matching profile to load its adapters and sampling schedule.

- **pi-H3 1.5**: now the default for **2- and 4-step DWD** on full **33B** and Pruned **20B** models: closer to your start image, less flicker, same speed, no video decoding. Select **pi-H3 Release > 1.0** to use the previous version. New **pi-H3 1.5 FL2VA 2 Steps / 4 Steps** profiles also support regular and Pruned FL2VA.

- **SolarWM**: explore a world with precise camera controls from a **start image and scene description**. Choose **Worlds > Explore**: **WASD** moves, **arrow keys** turn and tilt. It retrieves older views when revisiting places; save and resume later. Each **0.7-second move** takes about **5 seconds at 832×480 on an RTX 5090** with weights in VRAM. Output is silent; text events are unsupported.


## 2nd of December 2026: WanGP v20.40 - Drawing the Line

- **H3 Lightx2v Turbo Fusion LoRAs**: Lightx2v, Pika Flex and Larry Turbo combined into one acceleration LoRA, available in **4-step and 8-step** profiles for **Ref2VA, Pruned Ref2VA and TTS**. Choose **Lightx2v Ref2V Fusion** in the accelerator profiles; the **8-step** version is now recommended for Ref2VA and is used by Deepy's existing Lightx2v templates.

- **SVG Support**: view vector drawings in the **Gallery**, zoom without losing sharpness, and reuse them as **start or reference images** for models. WanGP converts the drawing to pixels when an image input needs them and preserves generation settings in SVG outputs.

- **Unlimited-SVG Vectorizer**: turn an image into an **editable vector drawing**, directly from **Post Processing**, **Late Post Processing**, **Media Flow** or **Deepy**. Choose **Exact** for logos, icons and diagrams, or **Artistic** for photos and paintings. Save **SVG**, **PNG + SVG File** or **PNG Only**, and open the **Preview** panel to watch the drawing take shape. [Vectorizer guide](docs/SPATIAL_UPSAMPLERS.md#unlimited-svg-vectorizer).

- **Qwen Image 2.1 Turbo DWD 7B**: **8-step** image generation and editing with up to **10 reference images**, with the final step drawing the pixels directly. Skipping VAE decoding reduces time and VRAM use, especially at **2K**. Results stay close to Turbo, with slightly softer fine textures. This version does not support masks, outpainting or RGBA output.

- **Ming Image 0.2 Design-Layer**: split a finished design or character illustration into **transparent PNG layers**, also saved together in a **ZIP**. Adds **character-rigging parts** and **bounding-box object extraction** to the existing design decomposition. The optional **Build a Character-Rigging Layer Plan** prompt enhancer helps separate hair, facial features, clothing and limbs for 2D animation.

- **RTX Spark Support**: for those fortunate to have one of these high end laptops, WanGP supports now their **shared-memory architecture** on Windows (only). Models fill available VRAM first, with overflow read in place from reserved system RAM. Models you switch away from can stay ready in RAM for faster switching back. Memory-profile, preload and pinning controls do not apply to these machines and will be hidden.

- **Direct Checkpoint Reads (Experimental)**: a new **Windows** option in **Configuration > RAM/VRAM Management** can speed up loading weights into reserved RAM or VRAM without keeping a second copy in the Windows file cache. This is only relevant if you have a **fast NVMe SSD (with at least 4GB / s reads)** With Memory Profiles 2 and 4, loading overlaps the first denoising step instead of pinning the whole model beforehand. **Auto** measures each drive and enables direct reads only where they are clearly faster. 

- **Qwen 3.8 Flash**: power Deepy Prime with the best version of Qwen. It runs on most PCs, but is much faster on systems with **96 GB of RAM or more**.

- **Showrunner Fixes**: approved takes stay selected when Showrunner creates an unrequested alternative. Changing a shot's action, camera or cast now flags an outdated prompt; **Fix…** rewrites it before rendering, while **Render again** uses the prompt as written.

## 27th of November 2026: WanGP v20.30 - Just for the Challenge ...

- **MAGI-2 Preview**: while waiting for the full MAGI-2 model enjoy the largest open-source video-generation contender: **114B parameters**, a **70 GB NVFP4 transformer file**! Bow before the power of MMGP: MAGI-2 runs at full speed with only **8 GB of VRAM** ... if you have **96 GB of RAM**. But full speed doesn't mean fast: **100 steps**, with neither CFG nor step distillation.

  This model uses a two-stage process: first generate a **10-second preview with sound** at around **896×512, 12.5 fps**, then refine it to **1080p, 25 fps**. Use the separate **Preview** and **Refiner** models, or the **1080p** model to run both stages automatically.

- **Inkling 2 Mini for 10–12 GB of VRAM**: another brain for Deepy Prime less smart, but should be faster on GPUs with less VRAM. Choose the new **GSQ-RCO Q2_K_XL** version under Deepy's **LLM Version**.

- **Kandinsky Image Upscaler**: a very good image upsampler, with **×2 and ×4** scaling and adjustable **Creativity**. The video upsampler was slow and produced poor results, so it didn't make it into this release.

- **LingBot-Map 2**: reconstruct a coloured **3D scene and camera path** from photos or video with only **2 GB of VRAM**. Supply at least **eight overlapping views of a static scene**.

- **H3 Refiner**: the new **Self Refiner** in **Quality** can improve composition and motion and reduce flicker by refining selected steps. Automatic mode adds about **50–80% to denoising time**. Requires **Euler** and **No Skipping**; lower **Strength** for gentler changes on few-step models.

- **ABot-World**: **Iris 5B** turns a start image and scene description into an interactive world. **Walk, look around, jump, sprint or crouch** with keyboard controls, and introduce events through text. Optional character views help preserve your character's identity. Save your world and resume exploring it later.

  For **Optional character views**, upload up to **five separate images of the same character and outfit**, in this order: **head close-up** (front-facing, shoulders up, whole head visible), then **full-body front, left, right and back views**. You can stop after any view, but don't skip positions. Square crops work best; any background is fine. The character should already appear in the **start image**, at the intended position and camera angle.

## 26th of November 2026: WanGP v20.21 - No Time to Wait for a Gen

- **Faster WanGP Startup**: WanGP should be twice as fast to launch

- **Less Time Between Gens**: unchanged LoRAs remains loaded in RAM between two gens, output video can be saved asynchronously when starting a new gen, Hardware NVidia encoding for faster h264/h265 video save. Thanks to *@space3* for the suggestions.

- **Maintenance Tools**: In **Config > Performance** purge your Triton cache (sometime solves performance issues), **Config > Outputs > Gradio Media Cache**, purge temp gradio files, thanks to *@JedsDeadBaby* for the original PlugIn

- **Sensenova u1.6**: the **Best Infographics Generator** has been upgraded. It contains an optional **Self Correcting** tool that will fix automatically bad spelling or layout errors. Note that to get the best speed the correcting tool needs Memory Profiles 0/1/3

- **Inkling 2 Mini SpeedUp**: up to 50% faster

- **Qwen3.8 27B - Bonsai 2.5**: the smallest Qwen 3.8 used by Deepy Prime has been upgraded and now is much smarter while still being able to run with only 8GB of VRAM

- **SparseGP**: the new kernel repository replaces SpargeAttn and will bring together all optimized cuda and hip kernels used by WanGP, including **SpargeAttn** and **Sol3**.

- **Sol3**: improved quality and support for every model, with a **10-20% speedup** and potentially even larger gains at very high resolutions or with longer videos. Install **SparseGP** to use the optimized CUDA kernels.

- **Ming Image 0.2**: claims to be the new best image generator, with support for both plain-language prompts and structured **JSON prompts**. Use the **Prompt Helper** or **Prompt Enhancer** to build your JSON prompts.
 
## 22nd of November 2026: WanGP v20.12 - To the Extreme… and a Little Further

- **pi-H3 with optional DWD**: new H3 FL2VA variant **2 or 4 steps**, that claims to be the fastest. **pi-H3 DWD** draws the frames in its last step, so it is **Decoding Without a Decoder**. Choose 2 steps for quick experiments and 4 for more detail. The new **pi-H3 FL2VA 2 Steps / 4 Steps** accelerator profiles bring the same step counts to standard and Pruned FL2VA models while keeping the regular video decoder.

- **Extreme Chunker: One More Squeeze of VRAM**: with low VRAM GPU if ordinary chunking is not enough, **Auto** can now switch to **Extreme** for supported models. It processes smaller pieces to lower peak VRAM further, at the cost of speed (10-30% slowdown). Still much faster than spilling to RAM. With Extreme Chunker **H3 1080 15s requires now 5.9 GB of VRAM !**

- **SageGP**: It is a new kernels wheel that is a drop in replacement for Sage2/Sage3. RTX 50XX owners get three attention choices in *Configuration > Performance*: **sage2 gp** for SageAttention 2-level precision with a *10% speed boost*,**sage3 gp** for sage 3 speed but at *twice the precision* and **sage 2/3 adaptative gp** to balance speed and precision with the current content,  **Run the First Denoising Step in Precise**, enabled by default, helps keep the composition closer. Install **SageGP 1.0.2** for the PyTorch 2.10 environment; the adaptive and sage3 modes also need **Triton 3.6+**. [Installation and mode guide](docs/INSTALLATION.md#sagegp-attention-modes-rtx-50xx). SageGP is also installed by WanGP Manager for RTX20xx / RTX30xx / RTX40xx. Although there is no speed up or precision gain for these GPUs, it contains extra kernels used by Extreme Chunker.

- **Inkling 2 Mini Joins Deepy**: a new **Uncensored LLM** for **Deepy Zero, Deepy Prime and the Prompt Enhancer**. Choose **Inkling 2 Mini VL Uncensored** in *Configuration > Deepy / Prompt Enhancer*. Checkpoint requires 20GB  but it can run on 10GB-16GB VRAM cards at a speed cost. Its optional **DSpark** speculative decoding adds about 1 GB of VRAM; with **Number of Tokens** on **Auto**, it adjusts how many tokens it predicts ahead. Mini name, grown-up appetite.

### Showrunner: Keep the Cameras Rolling

- **Shots That Pick Up Where You Left Off**: choose a shot's **Start and end** pictures, take a frame from a neighbouring shot, or **Go on from the shot before it** to continue its movement and sound. Shared frames are removed from the new take so the edit avoids a repeated overlap. A long shot with an end picture can be **Split** into connected shots. Choices depend on the video model, and Showrunner flags when a changed neighbouring take or trim means a connected shot needs another render.

- **“And After That…”**: queue your next request with the **clock button** beside Send, or **Ctrl+Enter**, while Showrunner finishes the current task. Requests run in order after successful completion and stay waiting after a pause, stop or error.

- **Upscale this version** on Deliver creates a larger version of the finished edit using an enabled upsampler. **Lyrics as subtitles** is now a separate, **off-by-default** choice for cuts playing the song; spoken dialogue and narration still produce automatic subtitles. [Showrunner guide](docs/SHOWRUNNER.md).


## 17th of November 2026: WanGP v20.00 - VRAM and RAM so Low You Can't Measure Them !

- **Even Less VRAM, Again!** Thought VRAM usage couldn't get any lower? The new **Smart Inputs Chunker**, which replaces the Attention Head Splitter, lets you generate **15 seconds of H3 video at 1080p with only 8 GB of VRAM!** Best of all, generation takes in the worst case **1-2% longer**. Find it in *Configuration > Performance > Smart Inputs Chunker* and choose **Auto** to use chunking only when VRAM would otherwise run short.

- **VAE RAM/VRAM Reduction**: GPUs with limited VRAM just got a free quality upgrade. VAE decoders can now use much larger tiles within the same memory budget, improving output quality. WanGP automatically picks the largest tiles that fit, or skips tiling when the whole frame fits. Choose **Auto** in *Configuration > VRAM Management > VAE Tiling*, or set a fixed share of VRAM. As a bonus, some VAE decoders, including LTX-2.x, get an **extra 10-20% speedup**. Install *WGPKernels 1.5.1* using the [installation guide](docs/INSTALLATION.md#wgpkernels-installation).

- **Infinite Sliding Windows**: Low on RAM? Say goodbye to the **3,000-frame limit**! Keep extending your video - forever and ever - while **RAM usage stays steady** as the video grows. Each new window is appended without re-encoding the earlier ones. 

- **LongCat Avatar 1.6**: Put Infinite Sliding Windows to work with talking-head videos featuring **one or two people**. Animate a reference image from speech and generate several minutes with little visual degradation. All LongCat models also gain an optional **KV Cache** accelerator; paired with the distilled model, it can generate several seconds of video in just a few minutes.

- **RMBG 3.0**: Generate detailed **grayscale alpha mattes in 4 steps**, preserving fine details, soft edges and transparency for cutouts and compositing. Select **Fibo 2 > RMBG-3.0** under the Fibo 2.0 family, supply a reference image and use the default prompt.

- **ZONOS3 Mini**: Fast, expressive speech in **43 languages**, with **27 built-in voices** or a voice cloned from a short recording. Shape the delivery with voice presets and cues such as `[happy]` or `[whisper]`, adjust voice characteristics, or create dialogues with up to **three speakers**. The small model generates speech much faster than real time.

- **Background Remover**: Choose from **U²-Net**, **BiRefNet General** and **Bria RMBG-2.0** in *Configuration > Extensions > Image Preprocessors*. Use U²-Net for speed and a smaller memory footprint, or try the alternatives for finer edges and difficult cutouts. Your choice applies to reference-image cleanup.

- **Deepy Skills**: Teach **Deepy Prime** reusable workflows, from your preferred character-sheet layout to the checks you want before a video is finished. Import a `SKILL.md` file or a skill ZIP, then read, edit or delete it in *Configuration > Deepy / Prompt Enhancer > Skills*. You can also ask Prime to save a successful method as a skill. Prime reads matching skills when needed, and connected MCP agents can use the same skills.

- **H3 Ref2VA: Swaps and Control Video Injection**: Choose the **BFS Character Swap v1.1 (Aligned Guide)** preset to replace the main person in a **Control Video** with a character from a **Reference Image**, keeping the scene, camera and performance. The new **Aligned Guide** process uses each control-video frame to guide the matching output frame, with LoRAs trained for this mode.

## 12th of November 2026: WanGP v19.292 - Bonus Track
- **Qwen Image 2.1 Viggle Image Swap**: a Qwen Image 2.1 variant and **Showrunner's default frame painter for Viggle Remake character swaps**. Replace one or several people in **6 steps**, keeping their poses, expressions and the scene's framing. Add the **source picture first**, then one **character sheet** per person; the picture's aspect ratio is preserved at about **1 megapixel**. Results can be slightly darker.

- **H3 HyperFlow LoRA**: bring **8-step** generation to the standard and Pruned **Ref2VA** models with the new **HyperFlow Ref2VA 8 Steps** accelerator profile.

- **H3 Regenerate 2K IC**: **better identity preservation and fewer hallucinated details** than the previous Regenerate release, which could invent features and change faces. IC uses the draft itself as a reference to add detail while keeping its identity, lip sync and composition, with the original soundtrack. Finish at up to **2560x1440** in **3 extra steps**: **6 + 3** on **HyperFlow Flash Ref2VA**, or **8 + 3** through the **Ref2VA preset**; tiling reduces memory use and works much better here than before.

- **H3 LoRA compatibility**: improved LoRA loading on supported merges of Pruned models, fixing the rejection of adapters such as **Neat Prime** on **DaSiWa GXS v5**.

- **H3 DMAD accelerators**: generate video with sound in **4 or 8 steps** on FL2VA and Ref2VA: choose 4 for speed or 8 for better quality. The profiles apply the matching LoRA and settings automatically. The new **DMAD Re-noise** sampler also supports **H3 Turbo Neat Prime**.

- **Official H3-Image**: MiniMax's own image model generates from text, or edits and combines up to **16 reference images**, in **6 steps**. It works best around **16 megapixels** with detailed descriptions; dedicated prompt enhancers help expand short requests. Choose the full **33B** model or **Pruned 20B**, which produces nearly identical images with a smaller download and faster loading. H3 Image seems to be the **best image swapper** for Viggle.

- **H3-Image: pDMD + LoRAs**: generate in **2 steps** for speed or **4 steps** for crisper detail. Two-step denoising takes less than half the time of the usual six steps; tested 4 MP images finish about **25% sooner** overall. H3-Image now shares the H3 LoRA list, so you can also try video style, realism and character LoRAs on stills, though their effect may be weaker or different.

- **Faster Deepy and Prompt Enhancer on Qwen3.8 27B**: once **GGUF kernels 1.0.30** are installed, Deepy writes its answers, tool calls and image or video inspections faster with the same quality: **up to 19% faster** with the **Q3** and **Q2** checkpoints and about **4%** with **Q4**. The new optional **Faster Context Reading** setting lets Deepy read tool results, documents and restored conversations **up to twice as fast**, for about 140 MB of VRAM while reading.

- **Showrunner: choose who sings**: have an uploaded or generated song sung by a cast member or a supplied voice sample, including **two voices for a duet**. Use **Change the voice** on an existing song or **Sung by** before composing. The music, lyrics and timing stay, so existing shots keep their lip sync. Requires **SeedVC v1.0 Singing** in **Configuration > Extensions**.

- **Low RAM Continue Video & Late Post Processing**: extend or post-process long videos without loading them whole into RAM. Continue Video reads only the ending frames for generation and adds each new window without re-encoding earlier ones; a source needing conversion is processed once, in chunks. Now supports **Lanczos, FlashVSR, SeedVR2, RelayVSR, DLSS 5, LTX-2 upscalers and LTX 2.5 Detail Refiner**, plus **RIFE / DLSS frame interpolation and Film Grain**. LTX-2 uses the same window handling as Media Flow, with aligned audio for upscaling and detail carried across refiner windows. HDR continuation, face refiners, and interpolation combined with an AI upscaler still need the whole video in memory. **Media Flow** remains best suited to very long videos, with pause/resume, manual chunk sizing where supported, and original audio preserved without re-encoding.


## 8th of November 2026: WanGP v19.25 - Showrunner Makes and Remakes

- **Viggle Remake**: recast one or several people with **Swap**, or change objects, backgrounds, weather and lighting with **Edit**, while keeping the original motion, camera, timing and soundtrack. Supply your video, one to four frames from it edited to show the new look, and a prompt describing the result. An optional mask keeps everything outside the changed area exactly as it was. Works best at **720p**, with faces clearly visible and characters facing the camera; small faces and rapid cuts remain challenging.

- **Showrunner Viggle Remake**: too lazy to do all the preparation work required by Viggle Remake? Ask Showrunner: it splits long videos into shots, extracts and edits the reference frames one by one, checks the results and writes the prompts for you. Review the prepared frames, then let it render each shot and put everything back together with the original timing and soundtrack.

- **Showrunner Draft / Final**: try shots at **480p** to check the look, framing and timing before spending time on full-resolution renders. Switch to **Final** to reuse the chosen take's prompt, seed and reference pictures at the target size, without another planning pass. Both takes stay available to compare; judge lip sync at the final size.

- **Showrunner: more control**: drop your own videos or pictures onto **Add a shot**, and drop sound onto a shot to add a soundtrack. Save prompt rules per model template, including style instructions and LoRA trigger words, for reuse across productions. Export a production as a **ZIP** to back it up or open it in another WanGP, with its shots, media, versions and exports.

- **LoRA speedups**: LoRAs add work at every generation step, so using them comes with a speed penalty. New optimisations reduce that extra denoising time to around 10%. 

- **RelayVSR**: a fast new upscaler for real-world and generated images and videos, with the original **x4 model** and **LightX2V's native x2 version**. X2 is used by default for scales up to x2, taking less memory and running more than twice as fast as using the x4 model for the same scale. Long videos need no more working memory than short ones.

- **FlashVSR**: spend less time upscaling, with around **30% faster denoising** in tested FlashVSR+ Turbo

- **TaoMate-FVSR Face Refiner**: sharpen lips, teeth, skin and eyes on up to five faces, with optional soundtrack guidance for mouths. Best on close-ups; mouth movements can change. Use it after generation or through **Late Post Processing**, without a prompt, while keeping the surrounding video unchanged. See the [refiner comparison](docs/PROCESSING.md#face-refinement).

- **NitroFusion2 Z-Image Turbo**: generate images in **1 to 4 steps**, with **2 steps by default**, for faster prompt and composition experiments. Pick an **Accelerator** profile to apply the matching settings automatically. It uses the same memory as Z-Image Turbo and shares its LoRA folder.

- **H3 HyperFlow Flash**: generate video with sound in **4, 6 or 8 steps**, from text, start/end frames or references. The smaller **14B** models need less RAM; at the default 6 steps, denoising takes about a third less time than 8-step PDD. Matching H3 LoRAs are supported, though their effect can be weaker.

- **H3 Image: pDMD + Regenerate**: generate and edit images in **2 or 4 steps** with pDMD: 2 steps is about **2.5x faster** than the usual 8, while 4 gives more detail and better text. Add **Regenerate 2K Detail** after either a 2-step or 8-step draft for a three-step detail pass at full resolution; faces can change.

- **Singularity V1.3 + LoRAs**: the **Pruned 20B** release joins H3 for those who prefer its look. Matching Ref2VA LoRAs, including Turbo accelerators, now load on V1.3 and the WAS V2 r2 repack that previously rejected them.

- **WanGP Manager 0.1.15**: a new **Update WanGP** shortcut on the Overview takes you straight to updating to the latest release, with a summary of what changed since your version. Manager also notifies you of its own updates, and **Open in App** now supports dragging files into WanGP and moving items within its pages, including Showrunner.

## 4th of November 2026: WanGP v19.14 - The Show must Go On

### Showrunner 0.2.1
  - **Places that stay the same**: a kitchen or a cockpit no longer changes from shot to shot. The showrunner makes a picture of each recurring place and shoots in it, or uses your own photo.
  - **Fix what is wrong, keep the rest**: pause on a problem or pick shots, say what should change or press **+** to insert a shot. Only that changes; compare with the previous version and go back in one click. Bigger changes (a new actor, a new song) stay one sentence away in the chat.
  - **Voices and songs that hold together**: each voice is checked against its cast card and each line against its voice, so a man does not sound like a woman and a voice does not change between lines. Lines that are not really sung are found before any shot depends on them, subtitles follow the singing, and a shot inserted in a music video keeps every later shot in sync with the song.
  - **Deep Review**: one click measures a finished version against its script (words, subtitles, voices, lips, sound and picture), then the showrunner looks at every shot. Each finding says where and what, and goes to the fix window in one click.
  - **Faster and clearer at every step**: a new request on the production you just worked on starts in seconds, the panel says what the showrunner is doing right now, silent shots play their whole video, and comparing versions has a bar to jump to any moment. Turn on **Show the Deepy tab** in **Settings** to follow Deepy's thoughts and every step.
  - **Let the video model speak**: set **Voices** to **From the video model** in the Brief, or just ask the showrunner, and MiniMax H3 says the lines itself with its own sound, with nothing recorded first and no speech model needed. **Even voices** on the Timeline brings every shot to one level in the export. A voice can change from shot to shot and a take can change or add words, so listen to each one: this suits short pieces best.
  - **Long takes and shots by hand**: give the Brief a **Shot length** range, such as 8 to 15 seconds, to leave the usual 5-second shots behind. **Render now** makes a shot from what you wrote, with no language model and no showrunner, so you can build a whole production by hand, even without Deepy Prime.

### 3D

- **Qwen3.5 GLB 3D Coder 4B** turns a description and an optional reference image into a low-poly game asset. Ask for movement to export an animated GLB, or enable **Save Three.js Source** to keep the editable scene.
- **Pixal3D Multi-View Shape** builds a mesh from front, right, back and left views. Upload four images in that order or one horizontal turnaround sheet.
- **Pixal3D Native Texture** paints PBR materials on a new or existing mesh from one image or four views.
- **Speridlabs Idol** brings new weights to TripoSplat. Turn a single photo or render of an object into a 3D Gaussian splat you can rotate in the gallery or export as a PLY. Choose **Photograph** for a wider crop.

### WanGP Manager 0.1.14

- **Updates that reinstall less**: your Python environment is kept when it still fits the new version and your plugins.
- **Free disk space**: remove old rollback versions under **Update WanGP → Saved versions and rollback**.
- **More reliable start**: many plugins no longer make a start fail, and if one does fail, the console says why.

[Download it](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager.exe) and choose **Update in place**.

### Other
- **H3 Image**: [P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) by Pruna AI turns MiniMax H3 into an image model: **8-megapixel stills in 8 steps** without guidance, from text or by editing with up to 8 input images. Select **MiniMax H3 → P-H3-Image 8-Step 20B**. 
- **H3 Distilled Text Encoder**: choose **Distilled Qwen3-VL-4B** under **Text Encoder** on the H3 models for **about 5 GB instead of 27 GB** (INT8) and about half the encoding time.
## 30th of October 2026: WanGP v19.02 - More Treats Than You Can Handle

- **Showrunner**: from a brief to a finished production of up to ten minutes: a music video, a short film, an ad, a trailer or an illustrated story. Deepy Prime becomes your showrunner: it plans every shot, casts, shoots, checks its own takes, redoes the failed ones and assembles the cut ([Showrunner guide](docs/SHOWRUNNER.md)).
  - **The same cast from start to finish**: faces, outfits and voices stay consistent across dozens of shots, costume changes included, and long productions get titles and chapter cards.
  - **Music videos cut on the song**: shots follow its parts and bars, with lip-synced singers. No song yet? The showrunner composes one.
  - **You stay the director**: review the plan before any video is generated, approve takes or ask for reshoots, add new pictures or voices, and ask for changes in plain words at any time. Every change, yours or the showrunner's, can be undone.
  - **Instant editing**: the Timeline plays the cut at once, without rendering, and titles are drawn over the picture, so they are always sharp and spelled right.
  - **Every version kept**: compare versions side by side, go back to one or branch it into a new production. Exports come with subtitles and a levelled soundtrack.
  - **Works with your models**: Showrunner uses Deepy's templates, your own included, and can pause to free the GPU for other work. It needs Deepy Prime, with a local model or a remote agent.


- **Nemotron Transcription**: turn speech into text offline, with little VRAM: who said what (up to eight speakers, even talking over each other), when each word was said, subtitles, and translation to or from English, for recordings of up to an hour in 40 languages. **Q4 Experts** (32 GB of RAM) is the recommended version.
  - **Audio or video**: transcribe an audio file or a video's soundtrack.
  - **Jump in the recording**: the transcript shows under the Audio gallery player, as text or as a timeline per speaker; click a line or a turn to play from there.
  - **Subtitled videos**: get the video back with the transcript or translation as subtitles, shown or hidden with the new **CC** button of the Video gallery.
  - **Your names and words**: name the speakers, give the spelling of names and jargon, keep every hesitation or get clean text, with timings per turn or per word; translations can be timed and subtitled too.
  - **Deepy Prime**: ask for speaker-labelled transcripts, translations or subtitled videos once a Nemotron model is chosen in **Configuration > Prompt Enhancer / Deepy > Transcription**.

- **WanGP Manager (Experimental, Windows)**: [download the official app](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager.exe) for guided setup that selects the recommended GPU profile and installs Python and dependencies for you.\
  Keep several installations, update their dependencies and recommended kernels, try an older WanGP build or restore both source and environment from a saved version.\
  Launch WanGP in its own window or your browser; add existing Conda, uv or venv installations, update their dependencies and keep a rollback checkpoint.

- **Refreshed UI**:
  - **App bar**: apps sit side by side with an icon and a name, and the icons on the right open **Configuration**, **Apps & PlugIn Manager** and **Infos** (guides and About together).
  - **Full-screen apps**: Media Flow and Showrunner open full screen, also straight from `/media-flow/` and `/showrunner/`; **WanGP** brings you back where you were.
  - **Media Flow**: redesigned as an app, with help on its controls and its [guide](docs/MEDIA_FLOW.md) built in.

## 29th of October 2026: WanGP v18.888 - Are You Game?

- **Deepy Prime Can Now Build Apps**: turn an idea into a game, an interactive story, a music toy or an explorable 3D scene, with images, video, sound and 3D assets made by WanGP's generative models. Play in the chat, keep your creations in the new **Apps gallery**, save progress and share them as `.wgpapp` files. Deepy can keep improving an app in later conversations, including one someone else shared with you. This development preview is off by default: under **Configuration → Prompt Enhancer / Deepy → Python**, enable **Python Sandbox** and set **App Development (Advanced)** to **Web Apps**, then save. See the [Apps guide](docs/APPS.md).

- **3D Models, Organized by What You Want to Do**: start with **Create**, **Texture**, **Refine**, **Split**, **Animate** or **Reconstruct**, then choose a model for that task. Shape generation and texturing are now separate choices: use a preset to combine them in one generation, optionally adding new **Hi3D** refinement before also new **SUPRA-Tex**, **Hunyuan3D 2.1 Paint** or **TRELLIS.2 Texture** paints the result. Existing meshes can go straight to the matching tool with **To Input Mesh** in the 3D gallery. See the [3D models guide](docs/MODELS.md#3d-models).

- **H3 Regenerate for High-Resolution Video**: choose the **H3 Regenerate 2K 2 Phases** preset for a first pass at lower resolution followed by a new three-step refinement at the selected output resolution. It enhances fine detail while preserving the first pass's soundtrack. The previous workflow remains available through **H3 Original 2 Phases** and **H3 Vanilla 1 Phase (Reset)** returns to single-pass generation.

- **H3 Pika**: **six steps instead of vanilla H3's original 50**, with improved aesthetics, anatomy, prompt following and audio quality according to [Pika's evaluations](https://pika.art/blog/pika-h3-flex-research). Select the **Pika H3 Flex FL2VA / Ref2VA 6 Steps** accelerator profile.

- **H3 Singularity**: **clearer fast action, sharper distant faces and less glossy skin** than vanilla H3, according to [its author](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity). Singularity V2 focuses on combat, fantasy effects and stronger prompt/style control. Available in **33B** and **pruned 20B**.

- **More Room When RAM Runs Short**: WanGP automatically reclaims memory held by idle models to make room for the model doing the work. On Windows, it also frees cached checkpoint data left behind after loading, reducing RAM pressure when several generation and assistant models share the same PC.


- **Custom Sigmas**: pick your own *Denoising Sigmas* for H3, LTX2 and Wan

*Stories, rhythm games and 3D adventures made with Deepy. [Play all 10 demos and download their .wgpapp files](https://wangp.ai/deepy/apps/).*

## 27th of October 2026: WanGP v18.84 - The One World Generator

###  New World Generators
Create a world, then walk through it with the keyboard in the new **Worlds gallery**. Save your exploration to continue later, record the journey as a video, or capture a view for another generation. You don't need a 24 GB card to join in: **8 GB is enough to get started** and almost at **NO SPEED COST** thanks to **MMGPv4**. Don't expect miracles, though: near-real-time exploration depends on the model and a fast, recent GPU.

- **Hy-Nomas 8B** starts from a text description and remembers earlier views to help keep places and characters consistent. Walk around, turn the camera, or type an event such as "the fox sits down". Choose how much history it remembers and trade generation quality for quicker moves.

- **EVOKE Turbo 14B** starts from an image and keeps a memory of the scene's depth, helping places retain their layout when you return to them. It is a good fit for exploring streets, landscapes and interiors at **640×384**, though moves take longer to generate.

### Business as usual
- **H3 PTD RefAsymOPD**  another **high-quality PDD 8 steps**, the trick is here to apply a different LoRA at each step (as a consequence you will need 11GB extra RAM) 

- **H3 LoRAs Accelerators**: new **FL2V v1.3 / v1.1** and **Ref2V v1.0 / v1.1** accelerators.

- **Two MOSS Image Editors**: **Edit SFT** changes clothing, backgrounds, lighting or style and combines up to **four ordered references**. **Edit HQ v4** focuses on localized changes to a single image while preserving surrounding details; combining multiple images is more limited.

- **Fast Quantized KV Cache**: **MOSS Image Edit**, **Qwen Image 2.1** and **Wan Animate 2** now support quantized KV caches that make generation from image or video references much faster, even with **memory profiles 4 and 5**.

- **More Speed Boost and VRAM Savers**: update **WGPKernels to 1.4.3** and **GGUF kernels to 1.0.30** using the [installation guide](docs/INSTALLATION.md).

### Deepy Prime — Twice the Context, More Ways to Create

Thanks to the new **Q4 KV cache**, Deepy Prime can fit **roughly twice the context within the same VRAM budget**, or use less VRAM at your current context size.

Deepy Prime, your built-in personal assistant, can now:

- **Search the web** for facts and visual references, read pages and download assets. Web access is optional and off by default; no search API key is needed.

- **Find and install compatible LoRAs** from Civitai and Hugging Face for your chosen style or effect. Civitai downloads need your API key.

- **Create with Python**: add exact lettering, draw charts, assemble contact sheets, write timed subtitles, animate titles and build procedural 3D props in a restricted sandbox.

- **Automate batches** of image inspection, transcription and generation without filling the conversation with intermediate steps.

- **Generate 3D assets and worlds**, or continue a saved world from movement instructions before exploring it yourself.

- **Run Media Flow from chat**: restore, outpaint, upscale or smooth long videos and whole folders, with resumable batches and original audio preserved.


## 21st of October 2026: WanGP v18.21 - No GPU Left Behind

- **Profile 0 — More Speed with Less RAM (Experimental)**: a new, fully automated mode. WanGP gives fast Reserved RAM and spare VRAM to the model currently running, then makes those resources available to the next task. This makes switching between large models much friendlier to low-RAM PCs. Higher-end PCs may still get better results by choosing a profile manually.

- **RTX 20XX Gets a Second Wind**: older RTX cards now benefit from the new **WGPKernels 1.3.0** (please check *docs/INSTALLATION.md*) and faster local language-model processing. LTX-2.5 image and video VAE encoding, decoding, and upscaling are measured **4.8–6.8× faster**, turning jobs that were painfully slow into practical workflows.

- **Optimizations Across the Board**: many image, video, 3D, speech, and music models are now up to **10% faster** and use slightly less VRAM.

- **Faster Deepy, Prompt Enhancer, Speech and Music**: WanGP automatically selects the best acceleration supported by your GPU. When a language model is too large for VRAM, the CPU can work on the part left in RAM while the GPU handles the rest—often making responses about twice as fast. For instance, you can now run **Deepy Prime** with **Qwen 3.8 Bonsai** on an RTX 2080 Ti at **60 tokens/s**.

- **MiniMax H3 FastH3 Omni**: on RTX 30XX or newer, this new H3 variant combines the quality of the **PDD** process with **VSA sparse attention**. Best of all, it is an **omni** model that should work well for both **FL2VA** and **Ref2VA** workflows, which is why you will find it in the Ref2VA section. There is also an **NVFP4** variant that should bring the RTX 5090 close to real-time generation.

- **More Flexible H3 Two-Pass Generation**: the second pass has its own **Phase 2 Steps** setting and can use your selected LoRA accelerators instead of the automatic Turbo LoRA. Put accelerator multipliers before `|` in **LoRAs Multipliers**: for example, `1;0.6 |` uses the selected accelerator at strength 1 in phase 1 and 0.6 in phase 2. Use `1;0 |` to keep it out of phase 2 and retain the automatic Turbo LoRA there.

- **Fibo 2.0**: ranked as the **best open-source image generator**, it can also edit with up to **four references** or replace a masked area. **Edit Turbo** makes edits in only four steps. Prompts can be simple descriptions or structured captions, with extra help for rendering the intended text.

- **FlashVSR+ Turbo**: a new FlashVSR model that restores richer detail and runs faster at high resolutions. It supports images and videos, from **1× refinement to 4× upscaling**. Select it under **Configuration → Extensions → FlashVSR Spatial Upsampling → Model**.

- **Useful Extras and Fixes**: `--offline` prevents all downloads and clearly reports missing files. Linux DLSS Frame Generation x2 is easier to install, and several audio-model compatibility issues are fixed.



See full changelog: **[Changelog](docs/CHANGELOG.md)**


## 🚀 Quick Start

Choose a guided installation method from the list below.

1. **[Bat/SH scripts](#one-click-batsh-script-auto-installer)** — install and maintain WanGP from the included scripts.
2. **[Pinokio](#one-click-installers)** — use the community installer in Pinokio.
3. **[WanGP Manager](#wangp-manager)** — the experimental desktop app for guided installation, launching, updates and rollback on Windows and Linux.

Manual installation instructions follow these options below.

### One-click Bat/SH Script Auto-installer:

The 1-click automated scripts for both **Windows (`.bat`)** and **Linux/macOS (`.sh`)** make installation, environment management, and updates as seamless as possible. These scripts will not only install WanGP but also best acceleration kernels (Triton, Sage, Flash, GGuf, Lightx2v, Nunchaku) available for your config.

*👉 **Windows Users:** Double-click the `.bat` files. **Linux Users:** Run the `.sh` files in your terminal.*

#### **1️⃣ Installation (`scripts\install.bat` | `scripts/install.sh`)**

**Choose Installation Type**
- **Auto Install**
- **Manual Install**

**Manual Install**

If you selected Manual Install, you will be guided through:

1. **Choose your package manager**
2. **Name your environment**
3. **Select your Install Mode**

#### 2️⃣ Starting the App (`scripts\run.bat` | `scripts/run.sh`)
Once installed, use this script to launch the application. It runs WAN2GP using your active environment.

*   **⚙️ Customizing Launch Arguments (`args.txt`)**
    *   If you want to pass extra command-line flags to the launcher (like enabling advanced UI features or automatically opening your browser), create an `args.txt` file in your `scripts` folder.
    *   **Example `args.txt`:**
        ```text
        --advanced --open-browser
        ```

#### 3️⃣ Updating & Upgrading (`scripts\update.bat` | `scripts/update.sh`)
Use this script to get the latest updates for WAN2GP and upgrade dependencies.
* **1. Update:** Fetches the latest code from GitHub and updates requirements.
* **2. Upgrade:** Allows you to manually individually upgrade heavy backend components (like PyTorch, Triton, Sage Attention).

Triton recommendations follow both your GPU and selected PyTorch: **3.3.x with PyTorch 2.7**, **3.6.x with PyTorch 2.10** on RTX 30XX or newer, **3.2.x on RTX 20XX**, and **3.7.x with PyTorch 2.13** on AMD. Use **Upgrade** to correct an older Triton installation; **Update** alone does not change it.

#### 4️⃣ Managing Environments (`scripts\manage.bat` | `scripts/manage.sh`)
Use this script to manage and switch between your sandboxed environments safely.

* **Example Scenario 1: Migrating an Existing Setup**
    * If you have a folder named `venv` that works perfectly and want to use it with the new one-click scripts, run `manage.bat` and select **Add Existing Environment**.
    * Copy-paste the folder path (e.g., `C:\WAN2GP\venv`), select type `venv`, then use **Set Active Environment** to make it the default. Now `run.bat` and `update.bat` will target your existing setup.

* **Example Scenario 2: Testing New Configurations**
    * Let's say you have an environment named `env_stable` that works perfectly, but you want to try different components. Run `install.bat`, create a *new* environment called `env_testing`, and select **Manual Selection**. **Autoselect** installs the recommended stack for your GPU.
    * If the testing environment breaks, simply open `manage.bat`, select **Set Active Environment**, and switch back to `env_stable`. You are back up and running instantly.

---

### One-click Installers

In [Pinokio](https://pinokio.computer/), use the *wan2gp* or *wan2gp-amd* community script by **Morpheus**.

<a id="wangp-manager-experimental-windows"></a>

### WanGP Manager

Download the experimental desktop app for [Windows x64](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager.exe) or [Linux x86_64](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager-x86_64.AppImage). Open **Install / Add** to set up WanGP with the recommended GPU profile or register an existing installation.

The [WanGP Manager guide](docs/WANGP_MANAGER.md) covers installation, launching, updates, rollback and disk cleanup.

### Manual installation: (for RTX20xx - RTX50xx)

```bash
git clone https://github.com/deepbeepmeep/Wan2GP.git
cd Wan2GP
conda create -n wan2gp python=3.11.14
conda activate wan2gp
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

On Windows, install Triton in the same environment, using the command matching your GPU and PyTorch:

| GPU | PyTorch | Command |
| --- | --- | --- |
| RTX 30XX - RTX 50XX | 2.10 (recommended) | `python -m pip install -U "triton-windows>=3.6,<3.7"` |
| RTX 30XX - RTX 50XX | 2.7 / 2.7.1 | `python -m pip install -U "triton-windows>=3.3,<3.4"` |
| RTX 20XX | 2.7 or 2.10 (legacy Triton compatibility exception) | `python -m pip install -U "triton-windows>=3.2,<3.3"` |

Triton 3.2 on RTX 30XX or newer can crash YuE2's optimized INT8 ConvRot kernels because it lacks `triton.language.gather`. Upgrade Triton as above and restart WanGP. RTX 20XX must stay on 3.2 and uses the existing standard INT8 path; compatibility with newer PyTorch is not guaranteed upstream. RTX 50XX users should use PyTorch 2.10 / Triton 3.6 for WanGP's optimized INT8 and NV FP4 support. Linux normally receives matching Triton through PyTorch. See the **[Triton Installation Guide](docs/INSTALLATION.md#triton-installation)** for details and RTX 20XX limitations.

For optimized attention, install **SageAttention 1.0.6 on RTX 20XX** and **SageAttention 2.2.0 on RTX 30XX or newer**. SageAttention 2 requires an Ampere-or-newer GPU; GTX 10XX should use SDPA. On Linux, prebuilt SageAttention 2 wheels with CUDA Graph support are available from the **[WanGP SageAttention fork](https://github.com/deepbeepmeep/SageAttention/releases/tag/v2.2.0-linux.cg1)**. See the **[Installation Guide](docs/INSTALLATION.md#sage-attention)** for the platform-specific commands.

### Manual installation: (for GTX 10xx)

```bash
git clone https://github.com/deepbeepmeep/Wan2GP.git
cd Wan2GP
conda create -n wan2gp python=3.10.9
conda activate wan2gp
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/test/cu128
pip install -r requirements.txt
```

#### Run the application:

```bash
python wgp.py
```
If you are low on VRAM, there is a trick to increase the amount of VRAM available (between 1GB and 5GB of VRAM to be gained depending on the GPU): *disable GPU Usage in your Web Browser*.

Run *scripts/start-chrome-no-gpu.bat* or *scripts/start-chrome-no-gpu.sh* to launch Chrome without using your GPU. 

First time using WanGP ? Just check the *Guides* tab, and you will find a selection of recommended models to use.

#### Windows: Diagnose and Free VRAM

If you still run out of VRAM on Windows with an NVIDIA GPU, open Command Prompt in the WanGP folder and list the applications using GPU memory:

```cmd
scripts\gpumem.cmd
```

This shows per-process VRAM usage, sorted from highest to lowest, followed by total GPU memory usage. To attempt to reclaim idle VRAM, stop generation, activate your WanGP Python environment, and run:

```cmd
scripts\gputrim.cmd
```

Trimming briefly applies memory pressure to encourage Windows to move idle GPU allocations to system RAM, then releases its allocations and displays updated usage. It can briefly stall GPU applications, and savings are not guaranteed. By default, it refuses if a process other than the Windows desktop compositor uses more than 1 GB; close GPU-heavy applications before retrying.

#### Update the application (stay in the current python / pytorch version):
In [WanGP Manager](docs/WANGP_MANAGER.md#update-wangp), choose **Update & Start** on **Overview**. To review an available update without launching, choose **Update WanGP → Review update** and confirm **Update WanGP**. For another guided installer, use its update action or the included update script.

For a manual installation, get in the directory where WanGP is installed and:
```bash
git pull
conda activate wan2gp
pip install -r requirements.txt
```

#### Upgrade from Python 3.10, Pytorch 2.7.1, Cuda 12.8 to Python 3.11, Pytorch 2.10, Cuda 13/13.1 (for non GTX10xx users)
I recommend renaming first the old conda environment to avoid bad surprises when installing a different config in this old environment.

```bash
conda rename -n wan2gp  old_wan2gp
```

Get in the directory where WanGP is installed and:
```bash
git pull
conda create -n wan2gp python=3.11.9
conda activate wan2gp
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Once you are done you will have to reinstall *Sage Attention*, *Triton*, *Flash Attention*. Check the **[Installation Guide](docs/INSTALLATION.md)** -

if you get some error messages related to git, you may try the following (beware this will overwrite local changes made to the source code of WanGP):
```bash
git fetch origin && git reset --hard origin/main
conda activate wan2gp
pip install -r requirements.txt
```
When you have the confirmation it works well you can then delete the old conda env:
```bash
conda uninstall -n old_wan2gp --all  
```

#### Run headless (batch processing):

Process saved queues without launching the web UI:
```bash
# Process a saved queue
python wgp.py --process my_queue.zip
```
Create your queue in the web UI, save it with "Save Queue", then process it headless. See [CLI Documentation](docs/CLI.md) for details.

## 🐳 Docker:

**For Debian-based systems (Ubuntu, Debian, etc.):**

```bash
./run-docker-cuda-deb.sh
```

This automated script will:

- Detect your GPU model and VRAM automatically
- Select optimal CUDA architecture for your GPU
- Install NVIDIA Docker runtime if needed
- Build a Docker image with all dependencies
- Run WanGP with optimal settings for your hardware

**Docker environment includes:**

- NVIDIA CUDA 12.4.1 with cuDNN support
- PyTorch 2.6.0 with CUDA 12.4 support
- SageAttention compiled for your specific GPU architecture
- Optimized environment variables for performance (TF32, threading, etc.)
- Automatic cache directory mounting for faster subsequent runs
- Current directory mounted in container - all downloaded models, loras, generated videos and files are saved locally

**Supported GPUs:** RTX 40XX, RTX 30XX, RTX 20XX, GTX 16XX, GTX 10XX, Tesla V100, A100, H100, and more.

## 📦 Installation

For guided setup, see the [WanGP Manager guide](docs/WANGP_MANAGER.md) or [other installation methods](#-quick-start). The guides below cover manual installation and optional components.

### Nvidia
For detailed installation instructions for different GPU generations:
- **[Installation Guide](docs/INSTALLATION.md)** - Complete setup instructions for GTX 10XX, RTX 20XX to RTX 50XX
- **[Optional DLSS 5 Upsamplers](docs/DLSS5.md)** - Native-resolution refinement, spatial upsampling, and Frame Generation runtime setup


### AMD
For detailed installation instructions for different GPU generations:
- **[Installation Guide](docs/AMD-INSTALLATION.md)** - Complete setup instructions for RDNA 4, 3, 3.5, and 2

## 🎯 Usage

### Basic Usage
- **[Getting Started Guide](docs/GETTING_STARTED.md)** - First steps and basic usage
- **[Models Overview](docs/MODELS.md)** - Available models and their capabilities
- **[Prompts Guide](docs/PROMPTS.md)** - How WanGP interprets prompts, images as prompts, enhancers, and macros

### Advanced Features
- **[Deepy Assistant](docs/DEEPY.md)** - Launch Deepy in Gradio, CLI or standalone Web mode; configure tools, media references, saved sessions and phone access
- **[Authentication, HTTPS, and Reverse Proxies](docs/AUTHENTICATION.md)** - Protect web access, configure proxy hosting with `--public-url`, and set up MCP OAuth
- **[Remote LLMs](docs/REMOTE_LLMS.md)** - Configure Codex, Claude Code, and OpenCode providers for Deepy and Prompt Enhancer
- **[Loras Guide](docs/LORAS.md)** - Using and managing Loras for customization
- **[Finetunes](docs/FINETUNES.md)** - Add manually new models to WanGP
- **[VACE ControlNet](docs/VACE.md)** - Advanced video control and manipulation
- **[Processing Guide](docs/PROCESSING.md)** - Preprocessing, masks, sliding windows, and postprocessing
- **[Command Line Reference](docs/CLI.md)** - All available command line options

## 📚 Documentation

- **[Changelog](docs/CHANGELOG.md)** - Latest updates and version history
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** - Common issues and solutions

## 📚 Video Guides
- Nice Video that explain how to use Vace:\
https://www.youtube.com/watch?v=FMo9oN2EAvE
- Another Vace guide:\
https://www.youtube.com/watch?v=T5jNiEhf9xk

## 🔗 Related Projects

### Other Models for the GPU Poor
- **[HuanyuanVideoGP](https://github.com/deepbeepmeep/HunyuanVideoGP)** - One of the best open source Text to Video generators
- **[Hunyuan3D-2GP](https://github.com/deepbeepmeep/Hunyuan3D-2GP)** - Image to 3D and text to 3D tool
- **[FluxFillGP](https://github.com/deepbeepmeep/FluxFillGP)** - Inpainting/outpainting tools based on Flux
- **[Cosmos1GP](https://github.com/deepbeepmeep/Cosmos1GP)** - Text to world generator and image/video to world
- **[OminiControlGP](https://github.com/deepbeepmeep/OminiControlGP)** - Flux-derived application for object transfer
- **[YuE GP](https://github.com/deepbeepmeep/YuEGP)** - Song generator with instruments and singer's voice

---

<p align="center">
Made with ❤️ by DeepBeepMeep
</p>
