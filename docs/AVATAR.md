# Avatar

Talk face to face with an animated character. You speak or type; the character answers aloud, its face and body animated live as it
speaks. Deepy Prime is its mind, ZONOS3 Mini its voice and Vidu S3 Avatar its face, all running on your own GPU.

Open it from the app bar (**Avatar**), or at `/avatar/` for a full screen page.

## Starting a Conversation

1. Pick who you talk with: **Solo** for one character, **Group** for up to three together. **Change Cast** (or the people icon) opens the cast.
2. Click **Start Conversation**. The first start of a WanGP session loads the voice, the transcriber, Deepy and the avatar model, which
   takes a minute or two; the character then greets you and introduces itself.
3. Talk: hold the **Hold to Talk** button (or the **Space** key) while you speak and release it when you are done, or type a message and
   press **Enter**. You can cut in at any time. The browser stops the voice and discards unplayed video and queued lines,
   including other speakers. The conversation and replays keep the part that played.
4. **Pause** freezes playback. **Resume** continues from the same point. Sending a message while paused cuts in instead.
   The current line can finish rendering in the background. The next line waits for Resume.
5. **End Session** returns to the Solo or Group screen. It stops playback and releases the session's video history.
   The models stay loaded for reuse. Starting another conversation still warms up the new character's video.
6. **Unload** beside **End Session** ends the conversation and releases the Vidu transformer, refiner and text encoder.
   You can also use **Unload** on the Solo or Group screen after ending a session. The voice, speech recognition and Deepy stay available.

**Answered in** measures from sending a message, sharing a file or releasing Hold to Talk until your browser draws the first
speaking frame of the reply. **First chunk** ends earlier, when the server publishes the first video chunk containing speech.
The gap includes delivery, decoding and playback buffering. Hover over the timing to see the server's breakdown.

The avatar can render ahead of playback. Once the requested lines have been generated, Deepy can return to listening
or work on the next task while you still hear the reply. In a group the voices play in order, and the silence timer
starts when the last voice finishes.

When you interrupt, Deepy receives the playback times, the text already shown, the intended action and which lines
never played. Word timing is approximate. For lines with emotion cues, the voice model can also estimate how far it
read. The next video for an interrupted character starts with the last displayed frame available in the recording.
This discards the video cache for unseen motion. If that frame is unavailable the character restarts from its portrait.
With matching DLSS settings and frame size the replacement stream reuses the worker and resets its motion history.
There can be a small shift in framing when the model starts again.

When you come back later, **Resume Conversation** continues your last conversation where you left off: the character remembers what
you talked about, and wears the clothes and keeps the background it last took (a picture it held up is not brought back). **New Conversation** begins another one with the same cast. **Conversations**, above the conversation on the right,
lists your earlier ones, latest first: in a group, the conversations of every group, each with its characters' faces. Without a
session, choosing one shows it on the right (**Resume Conversation** then continues that one); during a session, it switches to it.

## Replaying and Exporting a Conversation

None of this needs a session: the conversation shown on the right (the last one, or one chosen under **Conversations**) can be
replayed and exported at any time.

- **Replay**: the round button beside a character's line plays it again on the character's picture, with its voice (the first replay
  of a line takes a moment to prepare). The button at the bottom right of the picture lists all the lines of that character.
- **Replay a request** with the round arrow at the upper right of your message. After you confirm, Avatar
  keeps that request, removes the later messages and their generated media, and answers it again. The new
  response may differ. Spoken requests reuse their transcript and recording. New uploads stay attached.
- **Rewind** lets you replace a request. Hover over your message and click the double arrow at its lower right.
  Confirm to remove that request and everything after it from the conversation. The cast waits for your new input.
  Avatar restores the earlier table, each character's last recorded frame and, for new conversations, their saved
  clothes, setting and props. Deepy continues with the recent dialogue. Rewind leaves shared memory notes alone.
  Avatar removes unchanged generated files it can trace to the discarded turns. Uploads, files still referenced
  by another conversation, previously downloaded exports and older untracked media are kept.
- **Export** (the film icon above the conversation, or **Export This Conversation as a Video** at its end): makes a video of the
  whole conversation, the characters on the left and the conversation on the right, each message written as it is heard; the pauses
  while the characters thought are cut. A strip shows its progress, then a **Download** button. You can close the page meanwhile: the
  video is made on the server, in the format of Configuration > Outputs (its video codec, container and soundtrack, on the GPU's
  hardware encoder when that setting allows it).
  - What you said aloud plays as you said it; what you typed is spoken with your voice when the conversation has requests you said
    aloud, else with your **About You** voice. The characters not speaking listen, as they do live.
  - In a group, every character is on screen, the one speaking outlined.
  - The video's metadata keeps what made it: WanGP's version, the characters' profiles, your name, and the settings of the
    conversation's sessions (avatar weights, text encoder, video quality, Deepy's model).
  - You can export during a session too, the conversation so far included; its voice then speaks your typed requests between the
    characters' lines. Conversations whose lines were not recorded (before replays existed) cannot be exported.

## Showing Things to the Characters

Ask for an action and the character can perform it while speaking. Try “Balance an apple on your head” or “Make a dove fly out
of your hat.” You can ask for a different setting or outfit, then continue the scene in the next reply. Short, clear actions work
best. Fine movements and the exact positions of objects can vary.

Vidu can create an outfit, prop or setting directly while the character speaks. In a game or story, the characters can
also change their looks on their own initiative. A specific item, such as a jacket you designed, can use your photo or
a custom image made for that purpose. A portrait that shows the shoulders and upper chest gives clothes more room
than a face filling the frame. For costumes, Avatar asks for a waist-up view unless the action specifies another shot.
It uses a garment photo as a clothing reference for the speaker. If a change misses, describe what you can see.
Deepy is prompted to retry the live direction and avoid claiming success from the spoken line alone.

The paperclip button shares an image, a video or a sound with the characters. They can look at it or comment on it. An image
can also supply something inside the scene. Try “Open this box”, “Let this kitten climb onto your shoulder”, “Wear this jacket”
or “Move to this beach”. For a literal picture, ask the character to hold up the photo. A character can use up to three
reference images at once.

## What the Characters Make for You

Try “Everybody, choose a costume and go to the Moon.” Then ask “Make a video of the three of you exploring the Moon.”
For the live scene, each character can change directly in their own window. Deepy can describe a shared background once
and Avatar includes it in each speaker’s direction. In a close-up, describe what you want to see behind the characters.
Avatar keeps each speaker’s outfit, setting and persistent objects separately. Try “Gizmo, keep a gold compass
clipped to your chest.” Move everyone to a different location and Gizmo keeps the compass. Ask to put the compass
away or return to the original outfit or background to reset that part of the scene.
For a video featuring the cast, Deepy is instructed to check your default video template with references first,
including on Replay, unless you name a model or template. Once the model is selected, Deepy aims for 15 seconds
within its limits. A duration you specify takes precedence.
Ask for a short conversation or specify exactly what each character should say.
Deepy is instructed to script the words or keep the characters silent with ambient sound. With MiniMax H3 Ref2VA,
it can pair up to three voices with their corresponding pictures. The samples guide newly spoken words.
A separate shot for each speaker can help. The model can still mix up voices, add words or miss lip sync.

Each selected custom voice contributes a named WAV excerpt of up to five seconds to the cast gallery. This leaves
the full voice sample used for live speech unchanged. For a preset voice, Avatar takes the excerpt from the first
suitable recorded line of at least two seconds. Deepy can also use those voices for separate speech requests.

For the separate video or group picture,
Deepy is instructed to call `avatar_photos` and pass one current image per requested character to a generator that accepts
those references. A character who has yet to speak can use its original portrait. Deepy can start creating the
separate image or video while the last line is still playing. If a recording is missing, the photo tool reports the
missing reference to Deepy.
You can also ask to use their original looks or to include only certain characters.

When you ask for a file, the character can put an image, video, sound, song or app on the table below its card. The table shows
the last three items. The conversation keeps a clickable thumbnail for each handoff, even after the table is cleared.
In the exported conversation the thumbnail appears first, then the video plays with its sound or the image
fills the screen for five seconds. Audio plays over the cast and chat with a moving spectrum and playback clock.
If several speakers hand over the same file together, the export plays it once and keeps each thumbnail.
The conversation continues after the last item. Apps and missing files have no playback segment.
In the live conversation, use the arrows to browse the other images, videos and sounds.
The button on a thumbnail copies the item to your own WanGP gallery, where it stays after the conversation.

Click **Play** on an app to open the Apps gallery player inside Avatar. You can move, pause, minimize, expand or download the app.
**Tell Deepy What Happened** minimizes it and adds a report to your message draft. Add your feedback and send it when ready.
Use **Copy to my WanGP gallery** on the thumbnail to keep the app in your Apps gallery.

A character can also look things up on the internet and tell you what it found, when Deepy has web access.

## The Cast

Five characters come built in, each with a portrait, a personality and a voice:

| Character | Personality | Voice |
| --- | --- | --- |
| Jack | A laid-back old fisherman and storyteller with a dry sense of humor | Easygoing (American, male) |
| Zoe | Upbeat, playful gamer and tech fan | Bright (American, female) |
| Gizmo | A cheerful household robot who takes everything literally | Robotic (flat, synthetic) |
| Zorp | A friendly alien tourist on a research trip to Earth | Alien (high, quirky) |
| Bruno | A supremely relaxed capybara, everyone's friend | Mellow (slow, deep, calm) |

Edit any of them, or click **New Avatar** to create your own:

- **Name** and **Personality**: who the character is and how it talks. Deepy plays this character for the whole session.
- **Look** (optional): a short description of the portrait, used in group conversations so the characters know what the others look like.
- **Voice**: one of the built-in voices (click a voice to hear it, click it again to stop it), or a voice of your own: **Use a Voice Sample** takes an audio file
  of one person speaking clearly, without music, 10 to 30 seconds being best (the first 60 seconds are used). The character then speaks
  with that voice, chosen with **Your Sample**; **Replace** or **Remove** it at any time. Use only a voice you have the right to use.
  Every character speaks at the same level, whatever its voice, including a voice copied from a sample; its emotions (a whisper,
  an exclamation) still make it a little quieter or louder.
- **Portrait**: one of the built-in portraits, or your own image. A head-and-shoulders picture facing the camera, in portrait
  orientation, works best. Leave some room above the head and beside the shoulders. Avatar widens tall portraits to roughly
  3:4 at the selected pixel budget. A group shares one video size so characters can take turns without reloading. Wider
  portraits can still be cropped at the sides.

Editing a built-in character saves it as a new character of yours; the built-in one stays.

**Export** (in a character's form) saves the character as last saved, with its portrait, voice sample, personality and look, in a
.zip file. **Import Avatar** (in the Cast window) adds a character from such a file, as a new character of yours: a way to keep your
characters, move them to another PC or share them.

## About You

**About You** (the person icon at the top) tells the characters who you are: **Your Name**, how they call you, and **About You**, a few
words they know about you (what you do, what you like). Both apply from the next session. **Your Voice** speaks the requests you typed
in an exported conversation: a **Male Voice** or a **Female Voice** (click to hear them, click again to stop), or a voice sample of your
own (10 to 30 seconds of you speaking clearly, without music).

## Settings

The gear icon opens **Settings**. Switch tabs to review your choices, then select **Done** to save both tabs or **Cancel** to discard changes.

### General

- **Idle Animation**: while you talk, the character keeps moving and blinking (On) or holds its last picture (Off).
- **When You Speak While Deepy Works**: what your words do while Deepy is making something it announced (an image, a video).
  **Let It Finish** (the default) lets it finish, then Deepy answers you. **Cancel the Work** cancels it at once and Deepy answers you
  without waiting: quicker when you change your mind, but a remark while you wait cancels it too.
- **Memory**: what the characters remember between conversations. Each conversation always keeps its own notes, so a resumed
  conversation goes on where it was. **Off** keeps it at that. **Avatars' Memory** lets every character and conversation share notes
  about you (your name, tastes, plans, what was talked about), kept apart from your main Deepy's notes; they are listed below the
  choice, where you can read them, forget one, or forget everything. **My Deepy Memory** uses your Deepy notes instead, shared with
  Deepy and the other apps (Configuration > Deepy > Memory, where shared memory must be on). A change applies from Deepy's next
  request.

### Performance

- **Video Quality**: the size of the video. 480p answers fastest; 540p and 720p look sharper but may not keep up with real time on
  every GPU, so the character can lag behind its own voice.
- **Rendering** groups presets by whether the refiner runs. The percentage is the generation size relative to **Video Quality**. The multiplier is applied to the decoded frames. Skipping the refiner halves their width and height before upscaling.
  - **Auto** gives **Fast** priority when the PC has up to 32 GiB of RAM and Avatar expects to stream weights. Otherwise Auto keeps the full refiner.
    - At **720p**, Auto uses **Balanced + (67% ×1.5)** on an RTX 5090 or equivalent and **Balanced (50% ×2)** on an RTX 4090 and other GPUs below that tier.
    - At **480p and 540p**, the RTX 5090 tier uses **Quality**. Other GPUs use **Balanced + (67% ×1.5)** with at least 20 GiB of VRAM and **Balanced (50% ×2)** below that.
  - **With Refiner** gives more detail. **Ultra** doubles the selected dimensions. **Quality**, **Balanced +** and **Balanced** deliver approximately the selected size.
  - **Without Refiner** saves memory and avoids transferring refiner weights. **Fast** restores the selected size. **Faster (67% ×2)** gives about 67%. **Faster (67% ×1.5)** and **Very Fast** give about half size. **Maximum Speed** leaves the browser to enlarge a quarter-size video.
  - The percentages apply to both width and height. Exact dimensions depend on the portrait and model rounding.
  - A saved combination from an earlier version can appear as an extra choice.
  - All modes keep the three denoising steps, text encoder, free-form directions and image references.
- **Upscaler** chooses how Rendering enlarges frames. **Quality** and **Maximum Speed** skip this step.
  - **Auto** shows the method it will use. It prefers **DLSS** when available and falls back to **FSRCNN**.
  - **DLSS** uses NVIDIA DLSS 5 Neural Rendering. It requires a compatible installation.
  - **FSRCNN** runs a small neural network on each frame. It downloads about 19 KB on first use and works without DLSS. It can sharpen edges but cannot recover all the detail lost when you skip refinement.
- Avatar starts the first video chunk as soon as the voice supplies enough speech. After that, Vidu can
  share weight transfers across up to four half-second chunks of speech already available. MMGP decides
  separately for audio and video as the amount of each model in VRAM changes. This works with every memory profile.
- **Deepy Engine** applies when you start or reopen an Avatar conversation. It leaves WanGP's saved settings alone.
  - **Auto** uses **Qwen3.8 Bonsai 2.5** on computers with up to 64 GiB of RAM and your configured engine above that.
    For Bonsai it enables MTP speculative decoding from 10 GiB of VRAM. Below that it turns speculation off.
  - **Use Current Deepy Engine** follows WanGP Configuration, including a remote engine.
  - **Qwen3.8 Bonsai 2.5 with MTP (64 / 10 GB)** predicts several tokens at once. This can speed up replies at the cost of extra VRAM.
  - **Qwen3.8 Bonsai 2.5 without MTP (64 / 8 GB)** frees more VRAM for Avatar by disabling speculation, even on a larger card.
  - The numbers suggest a system RAM range (up to 64 GiB) and a GPU size (10 or 8 GiB). Both choices also work on machines with more RAM.
    Both run the local 27B PTQ1_0 model with 32,000 context tokens. Context summaries run without thinking because thinking during
    compaction requires at least 48,000 tokens. The first use may download model files.
  - Both Bonsai choices inherit Deepy's KV cache quantization. **Video KV Cache** only affects the video model.
    For example, Deepy's Q4_1 with one INT8 prefix page and 1,024 recent INT8 tokens takes about 668 MiB at 32,000 tokens.
    The full context is allocated by default. Below 10 GiB of VRAM with VMM and CUDA graphs, Bonsai without speculation
    reads long prompts in smaller batches to reduce temporary memory. The desktop and other applications also need VRAM.
  - A request from the main Deepy chat or another app such as Showrunner returns Deepy to its usual engine.
    Avatar keeps its own conversation and resumes it on your next message. Changing engines takes time to reload the weights.
- **ZONOS Voice Weights** defaults to **Auto** for new settings. It follows the automatic choice for **Avatar Weights**
  even when you select a different avatar format manually. Auto selects **NVFP4 + Q4 Residual** on RTX 50 series GPUs
  and newer, and **W4A8 + Q4 Residual** on earlier GPUs. The dropdown shows the resolved format.
  Avatar downloads the selected voice weights on first use and reuses local files. Existing manual choices stay selected.
  Choose **Original (BF16)** for the original voice weights.
  **NVFP4 + Q4 Residual** and **W4A8 + Q4 Residual** compress the routed experts and include a second
  4-bit approximation of their rounding error. They save about 630 and 614 MiB of weights respectively in RAM and
  when the voice is loaded in VRAM. Timing and pronunciation can change. Start or reopen a conversation to switch.
- **Video KV Cache** controls how Avatar stores keys and values for previous frames. The dropdown shows the precision
  **Auto** will use. New configurations start on Auto. Saved manual choices stay selected.
  - Auto selects **Q4** below 12 GiB of VRAM, or with up to 32 GiB of RAM when Avatar expects to stream weights.
    It selects **16-bit** from 28 GiB of VRAM when the full model is expected to stay in VRAM. Otherwise it selects **INT8**.
  - **16-bit** keeps the original values. **INT8** uses about 53% of that space. **Q4** uses about 28%, including scales,
    and can change motion and fine details. Smaller caches also reduce transfers when the cache streams from RAM.
    These percentages apply to the video cache alone.
- **While Waiting for Speech** controls how much space Avatar leaves for Deepy. The video KV cache has its own setting.
  - **Auto** moves audio history, captions and image references to RAM at full precision and releases temporary buffers
    on profiles 4 and 5 or below 12 GiB of VRAM. On other configurations it keeps them in VRAM.
  - **Keep in VRAM** resumes the same speaker fastest.
  - **Release Temporary Buffers Only** frees working space without copying any of the three caches. With the MMGP VMM
    allocator, the same shapes can reuse the existing CUDA graphs.
  - **Move to RAM (16-bit, Exact)** also saves the three caches in RAM. **INT8** and **Q4** free the same VRAM
    with about 47% and 72% less RAM and transfer traffic respectively. Both can change the next animation after a
    pause. Auto always preserves full precision for these caches.
  - **Custom** lets you set each of the four controls separately. Existing mixed settings appear here. For a typical
    480p session at half resolution, the caption buffer takes 192 MiB and audio history takes 87 MiB. Temporary buffers
    and image references depend on resolution. A session with no reference images has no image cache to transfer.
  - These settings take effect when the model actually waits for speech. An avatar still generating idle motion is active.
    In a group, speakers share the active buffers. When they switch, the outgoing speaker's audio history goes to RAM
    and any caption or reference without a saved copy is encoded again when that speaker returns.
- **Avatar Weights** controls model precision. **Auto** selects **NVFP4** on RTX 50 series GPUs at any VRAM or
  Reserved RAM budget and **W4A8** on other GPUs. Both use a 4-bit transformer and refiner, about 13.6 GB for NVFP4
  and 13.7 GB for W4A8. NVFP4 gives the biggest speed boost when the weights stay in VRAM.
  Select **INT8** manually for maximum portrait fidelity (about 24 GB). Changing the setting reloads the avatar at its next line.
- **Text Encoder**: the model that reads the avatar's directions. **Auto** (the default) picks **8-bit** (about 10 GB) when your
  Reserved RAM holds it beside the avatar and Deepy, and **4-bit** (about 6.5 GB, a faster load) otherwise; 4-bit reads directions
  slightly less exactly, with no visible difference in tests. Changing it loads the avatar again at its next line.
- **Avatar Memory Profile**: how the avatar's models are kept in memory, as WanGP's memory profiles. **Auto** (the default) picks
  the profile for your GPU and shows which one; the avatar needs its models in VRAM to keep up with real time. The other profiles save
  VRAM or RAM but are slower. Changing it unloads the avatar, which loads again at its next line.

## Group Conversations

In a group, up to three characters share the screen. They answer you, and they talk with each other too: when you stay silent for a
while, they carry the conversation on. The speaking character is outlined and the others keep listening until their turn.

“Everybody”, “every body”, “everyone” and “all of you” address the whole cast, including the last speaker. You can also
name a subset or exclude someone. Try “Everybody, move to a beach at sunset.” Each character has a separate video, so Deepy
is asked to give each of them a line with its own scene direction in the same reply. An outfit or scene change refreshes
that character’s listening animation after the line.

In both Solo and Group, Deepy gets a titled **original portrait** for each character in the cast’s gallery. As soon as
the server finishes recording a line, it saves the last frame of the clip as that character’s **current appearance**.
If you interrupt, the browser reports the last frame you saw. Avatar restores that frame for the interrupted character
and rolls back any queued changes for speakers whose lines never played. The original stays available for identity.
Deepy can inspect these photos when needed. A resumed conversation can recover its own saved outfit or background from its
recording, even if another conversation used the same cast in the meantime.

The first time a character speaks in a session, its video takes a few seconds to start; after that, the characters take turns in
about a second, each going on where it was.

## How Fast It Answers

Hover over **Answered in** for hearing, thinking, directions and setup, voice and face times. You can move the pointer
into the breakdown to read it or scroll. **Thinking** runs from the end of hearing until Deepy hands the reply to Avatar.
For local Deepy, **Thinking breakdown** shows elapsed time and token counts for prompt processing, reasoning, response text
and tool calls. The spoken lines and actions usually arrive in a tool call. **Setup, waits and handoff** covers the remaining
time, including model loading and waits for the GPU. These rows divide the Thinking time already shown above.

**Face** begins when the first speech samples are ready and ends when the first speaking picture is published.
The detail shows how long the avatar waited for the GPU, restored the speaker, loaded weights, processed directions and audio,
generated the video, refined it and decoded the frames. A pass includes waits for any data it streams.
**Actual start buffer** measures the entire wait from the first picture arriving to its display.

**Live** updates the buffer estimate as each half-second of video arrives. While the voice is still being generated,
it allows for uncertainty in speech length if video generation runs slower than playback. Once the voice is ready,
it uses the actual duration. Playback already underway keeps its original start time.

When Vidu groups chunks, the first picture in a group can take longer and the next pictures can arrive
quickly. The playback estimate accounts for both gaps and the number of chunks in each group.
With fixed streaming, when the next audio packet is already queued the player can wait for the next video chunk
to measure the actual rate. If the buffer runs out, arriving video can shorten the remaining wait.

The browser uses the tightest margin from earlier replies of similar length to adjust the wait for this avatar.
Spare time can shorten the wait. Late frames can lengthen it. Each browser learns separately, and changing
settings or starting a new stream clears the browser's history. On interruption the server keeps measured speech
generation times for the same speaker and unchanged settings.

After the first spoken line of the reply finishes playing, **Playback** shows its speech duration and timing details.

- **Actual start buffer** measures the wait from receiving the first speaking frame to displaying it.
- **Adjustment from past replies** appears when the browser changed the estimate. A negative value means a shorter wait.
- **Last frame delivery** estimates the time from the server finishing the last video frame, including upscaling,
  to the browser receiving it. It includes JPEG encoding and transport. Browser and server clocks are aligned approximately.
- **Last frame arrival to display** shows how long that picture waited in the browser.
- **Tightest playback margin** is the smallest time between a picture being decoded and its original playback deadline.
  A large positive value suggests the line could have started sooner. A negative value means at least one frame was late.
  An early last frame alone can hide a delay in the middle of the line.

## Sharing a Performance Report

Open **Avatar → Settings → Performance → Performance Diagnostics**. Use **Download Report (.txt)** to attach a readable file to a support request or Discord message. **Copy Report** copies the same text. **Download JSON** saves the measurements for comparison. Nothing is sent automatically.

- **Diagnose Next Reply** measures the next message you send in an active session. Close Settings, send the message and let the first speaker finish. Open **View diagnostics** to see how long it took to start playback and where the time went. For a group this covers the first speaking line. If you interrupt, close the page or change speakers, the browser timing may be missing.
- **Quick Diagnosis** runs separate tests with the saved settings. End the session first and let any export finish. The tests use a temporary Deepy context, preset voice, built-in portrait and fixed audio for video. This separates voice speed from video production. A new stream includes portrait setup, so its first picture usually costs more than a reply in a running conversation.
- **Full Diagnosis** also varies context length, tests speculation off when available, compares automatic batching with single reads, runs 15 seconds of video, compares the enabled upscaler with no upscaling at the same generation size and changes the portrait. The same audio and seed are used for each paired video test. One comparison can be noisy. Repeat it before changing settings.

The report includes the Avatar **Deepy engine setting** and the [Deepy model and runtime settings](DEEPY.md) used for that test. For example, a conversation can use Bonsai 2.5 with MTP even when the main Deepy chat uses Qwen4 with DFlash2. Inspect **Loaded speculation** and **Loaded KV cache** when comparing two Auto configurations.

Compare **Decoded pixels before upscaling** when testing rendering modes. Maximum Speed reduces the backbone size and skips the refiner. With the VMM allocator, **Allocator recoveries during video** counts only recoveries during that particular video test. The process counter includes earlier work.

The isolated tests can load checkpoints and release tested models afterward. They do not change saved settings or add to the conversation. The first run may include disk reads, compilation and graph capture. The checkpoint read test leaves the file cache alone. A fast read with little system disk activity may have come from RAM.

Each chunk represents 500 ms of speech. **Average gap** measures publication speed after the first picture. **Minimum server buffer** is the worst cumulative lateness compared with publishing a chunk every 500 ms. The report shows which chunk set that minimum. For example, chunk 30 is due 14.5 seconds after the first. If it arrives at 27.4 seconds, playback needs at least 12.9 seconds of buffering. A fast average can still require buffering when several chunks arrive together. **Tightest margin** includes browser decoding. A negative margin means at least one frame missed its deadline.

The Deepy tests show the wait for the first output separately from the speed of the remaining tokens. Full Diagnosis also measures the cost of reading new input after resuming. In a live conversation, Deepy can do this while the last part of the speech plays. Use **Diagnose Next Reply** to check how much of that work is still needed when you speak.

For a reproducible issue, share both the live report and the isolated report. Save each before starting another test. The server keeps only the latest report for each app in memory. Reports include hardware, software versions, model settings and measurements. They omit messages, generated text, media, names of characters and local file paths.

## Getting the Best Speed from Your PC

The Avatar's settings start on **Auto**: they read your GPU, VRAM and RAM and pick for you. These tips explain the choices and what to change when replies feel slow.

1. **GPU speed sets the pace, VRAM sets what fits.** Even an RTX 5090 can need several seconds of buffering at native 720p. Set **Rendering** and **Upscaler** to **Auto** to reduce this delay. On Windows and WSL, you can [install DLSS 5](DLSS5.md). Where only DLSS Frame Generation is available, Auto uses FSRCNN for spatial upscaling.
2. **Check the response breakdown.** Face measures the first video chunk. Delivery and playback wait includes the time spent buffering enough video for smooth playback.
3. **With 64 GiB of RAM or less, leave Deepy Engine on Auto.** Avatar selects Bonsai 2.5 for its conversations. You can also select it explicitly to free memory on a larger PC.
4. **To use a cloud agent**, choose **Codex**, **Claude Code** or **OpenCode** under **Configuration > Deepy / Prompt Enhancer**, then **Use Current Deepy Engine** in Avatar. Answers count against your subscription.
5. **Auto selects the avatar weights and text encoder separately.** It can pair 4-bit avatar weights with the 8-bit text encoder when Reserved RAM allows.
6. **Keep Deepy in Reserved RAM only if the start screen suggests it.** Deepy's model then waits in locked RAM while the avatar speaks, so it answers sooner. It needs about 30 GB of **Reserved RAM** for **Base Model** and about 55 GB for **Base Model and All Experts** (Qwen4): 96 GB of RAM or more, never 64 GB. Without that room it slows the avatar badly, so leave it **Disabled**. It does nothing with a cloud agent.
7. **480p answers fastest.** Higher video qualities can fall behind the voice even on fast GPUs.
8. **Keep your kernels up to date.** **WGPKernels 1.8.0** runs the 4-bit avatar several times faster: without it, it runs on a slower path, and the start screen tells you to update (choose **Upgrade** in WanGP's update script). Current **GGUF kernels** speed up Deepy.
9. **Give the Avatar the GPU.** A generation running in the background, a game or a browser playing video slows every reply. Leave the **Avatar Memory Profile** on Auto. Below 12 GB of VRAM, all modes in **Without Refiner** use Profile 4 for weight streaming.

If **Directions and avatar setup** takes seconds on every change of action, check **Configuration > RAM/VRAM Management > Direct Checkpoint Reads**.
**Auto - Cache First** lets Windows keep the text encoder in the file cache when RAM permits. **Always** reuses cached pages but reads
missing pages directly from the drive without adding them to the cache. With **Always**, each new direction can therefore require
another read from disk.

**Keeping custom actions and image references on smaller GPUs**

Clothing changes, backgrounds and specific gestures are always available. The model loads the caption layers
when the direction needs encoding and reuses their result across video steps. All modes retain custom directions.
If **Maximum Speed** looks too soft, try **Very Fast**. It uses the same generation size and adds ×2 upscaling.
For low system RAM, use **Bonsai 2.5** for Deepy.
For a first memory test, choose **Video KV Cache → Q4** and leave the idle settings on **Auto** with profile 4.
If you want to test the same behavior on a larger card with another profile, select **RAM (16-bit, Exact)** for
each cache and **Release VRAM** for the temporary buffers. Try Q4 for individual idle caches if RAM is tight.

The full interactive path was tested with an 8 GiB GPU limit on a larger card and ample system RAM.
An 8 GiB card paired with only 16 GiB of system RAM remains unverified for this path.

## On a Phone

The page adapts to a phone held upright: the characters at the top, the conversation below, the message box above the home bar. Open
WanGP's address with /avatar/ at the end from the phone's browser. Phones let a page use the microphone only over https (or on the
computer running WanGP itself): over plain http, type your messages.

## Requirements and Limits

- Deepy Prime must be enabled (Configuration > Deepy). A local language model works, as does a remote one.
- The Vidu S3 Avatar Mini and ZONOS3 Mini models are downloaded the first time they are used.
- One live session at a time. When you use Deepy elsewhere, Avatar gives it back while listening or after the current turn. Speak again in Avatar to continue the conversation.
- The wait depends on GPU speed, memory bandwidth and how many weights fit in VRAM. When generation falls behind
  real time, longer replies need a larger buffer.
- The characters speak English.
- Vidu S3 is released under its own community license, which excludes some regions: check that your use complies with it.

---

> Applies to: The bundled Avatar Plugin (featured in the app bar on GPUs with 16 GB of VRAM or more, otherwise enabled from Apps & PlugIn Manager) with Deepy Prime, Vidu S3 Avatar Mini and ZONOS3 Mini.
