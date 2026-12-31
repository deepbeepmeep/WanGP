# Deepy

Deepy is WanGP's conversational media assistant. Tell it what you want to create or change, and it can generate, inspect, edit, extract, transcribe, merge, and transform images, video, and audio while keeping the context of your project.

Use Deepy when you want to work toward an outcome instead of manually operating every generation and post-processing control. For example, you can ask it to turn a portrait and a voice recording into a talking video, compare several results, or build a sequence of related shots.

**Deepy can make mistakes, so verify important results.**

## Choose Deepy Zero or Deepy Prime

- **Deepy Zero** is fast and lightweight. Use it for focused tasks such as generating one asset, editing selected media, extracting a clip, resizing a file, or producing a transcript. It works well with the smaller supported Qwen models.
- **Deepy Prime** is for projects that need planning or several connected actions. Use it when Deepy must compare compatible models, combine multiple media assets, inspect intermediate results, manage project files, or work with external MCP services. Prime requires a local Qwen4 or Qwen3.8 model, or a configured remote LLM.

Both versions share generation features, galleries, media references, and saved sessions. Both offer a dedicated video-with-references template. Choose the assistant in **Configuration > Deepy / Prompt Enhancer**.

## Enable Deepy

1. Start WanGP with `python wgp.py`.
2. Open **Configuration > Deepy / Prompt Enhancer**.
3. Choose **Deepy Zero** or **Deepy Prime**.
4. Choose a supported local model or, for Prime, a configured remote LLM.
5. Save the configuration.

Supported local choices are:

- `Qwen3.5VL Abliterated 4B`
- `Qwen3.5VL Abliterated 9B`
- `Qwen3.8VL 27B` (supports local Deepy Prime)
- `Qwen3.8VL Flash-Next 125B` (supports local Deepy Prime)
- `Inkling 2 Mini VL Uncensored` (supports local Deepy Prime)
- `Qwen4 35B-A3B VL` (supports local Deepy Prime)

For a remote Prime engine, see [Remote LLMs](REMOTE_LLMS.md). Once Deepy is enabled, **Ask Deepy** appears in the Gradio left dock. The CLI and standalone Web app use the same saved configuration.

## Choose an interface

| Interface | Launch | Best for |
|---|---|---|
| **Gradio + Web** | `python wgp.py --listen --server-port 7860` | Full WanGP controls on the PC plus a synchronized, phone-friendly Deepy app at `/deepy/`. |
| **CLI** | `python wgp.py --ask-deepy` | Terminal-based work without a browser or server. |
| **Standalone Web** | `python wgp.py --deepy-server --listen --server-port 7860` | A focused browser app for chat, galleries, and basic Deepy settings without Gradio. |

All interfaces use the same engine configuration, tool templates, and saved-session format. Use the same `--config FOLDER` and `--deepy-sessions-dir FOLDER` when you want separate launches to use the same configuration and sessions. `--config` names the folder containing `wgp_config.json`, not the JSON file itself.

### Use Gradio and Web together

While Gradio is running, open:

- `http://<PC-address>:7860/` for Gradio
- `http://<PC-address>:7860/deepy/` for the phone-friendly app

You can also follow **Web app ->** in Deepy's settings. Both views share the current conversation, galleries, selected media, settings, progress, and generation queue. Start a request on one device and follow, pause, stop, or inspect its result on the other.

The Deepy Web app and all open Gradio pages are synchronized while connected to the same WanGP process. Gallery workspace changes and completed generations appear everywhere, while each Gradio page keeps its own unsent generation form and draft values.

Closing every browser does not stop accepted work while WanGP remains running. Reopen the same address to recover the current view. Live sharing applies only to Gradio and Web clients connected to the same WanGP process.

### Use standalone Web

For the same computer:

```powershell
python wgp.py --deepy-server
```

For a phone or another computer on the local network:

```powershell
python wgp.py --deepy-server --listen --server-port 7860
```

Open `http://<PC-address>:7860`, using the PC's LAN address, such as `192.168.1.50`. Do not enter `0.0.0.0`; that is only the listening address. If the page cannot connect, allow the selected port through the PC firewall.

Standalone Web and CLI run as separate processes and do not attach to another running instance. To continue work in a different process, enable saved sessions, finish current work, stop the old process, and resume the session using the same configuration and session folder.

## What Deepy can do

You can ask Deepy to:

- generate or edit images
- generate video from a prompt, image, or compatible media inputs
- create a talking video from a still image and speech audio
- create speech from a description or voice sample, generate songs, and generate sound from a description
- inspect images, video frames, and 3D assets, or compare several visuals
- report useful media details such as dimensions, duration, FPS, frame count, and audio tracks, and for 3D assets their size and animation frames, and list the files a model saved beside a media item (its transcript and subtitles, the transparent frames of an RGBA video) and read the text ones, without needing file access
- extract images, clips, or audio; transcribe audio or video; mute or replace a video soundtrack; resize or crop media; compose assets side by side; and merge videos
- find available LoRAs, explain the active tool defaults, and answer WanGP usage questions

Prime can also:

- generate explorable worlds from a description, walked through with exploration instructions, or continue a world of the Worlds gallery; describe its worlds (scene, style, duration and each segment). Exploring a world stays yours, with the keyboard
- make 3D assets from a picture of an object, or from words by first generating that picture
- render views of a 3D asset at one consistent scale (front, sides, back, any angle, any animation frame, close-ups, and depth or normal images to guide other models)
- draw images from a precise layout, with shapes, text, and gallery images placed where needed
- build a character sheet: the same character from several angles with a title and labels, which then helps keep the character consistent in later images and videos
- measure audio levels and silences, separate vocals, convert or combine image channels, and mask named objects
- run Python in a sandbox to place exact text and layouts over generated images, draw charts and infographics, assemble grids and picture-book pages, extract palettes, write subtitle files from measured timings, build animated clips frame by frame, and model procedural 3D props that join the 3D gallery
- look things up on the web when you enable it: facts, dates, current events, references, what a real place, object or style looks like before writing a prompt about it, and LoRAs from Civitai and Hugging Face for a style or an effect, installed for the model it is about to use
- publish documents you can read, search and download as PDF (see [Publications](#publications-prime)), and carry out jobs on its own at the times you choose (see [Scheduler](#scheduler-prime))
- run the workflows that enabled Plugins offer, such as Media Flow's restoration, outpainting, upscaling and interpolation of long videos and whole folders (see [Plugin workflows](#plugin-workflows-prime))

Zero keeps a shorter tool list so that it stays fast and leaves most of its context for the conversation.

Prime is especially useful for requests with dependencies. It can create an intermediate asset, inspect it, revise it if necessary, and use the accepted result in the next stage.
Prime can use `remux_media` to mix stems into one audio stream, package separate selectable audio tracks, or add selectable subtitle tracks to a video. Subtitle files may be SRT, VTT, ASS, or SSA in an authorized workspace path; use `subtitle_tracks` with optional language, title, and default status. Existing video subtitle tracks are retained unless `include_video_subtitles=false`. With a video and subtitles but no audio inputs, compatible existing audio is copied; incompatible audio is converted only when the chosen container requires it. MP4/MOV subtitles use `mov_text`; MKV retains compatible subtitles or converts incompatible ones. Audio-only mixes follow the configured standalone WAV/MP3 format unless you request a supported output extension; separate audio-only tracks use M4A.

### Edit objects in a SAM 3D scene with Prime

For example, ask “Reconstruct the table and both chairs from this photo. Move the left chair to the right by half its width and show the result from the side. Keep only the final edit in the gallery.” The original scene stays available.

Prime can select separate objects with `create_mask` using `instances=true`, then use the photo and color mask with **SAM 3D Objects**. The `scene_objects` action lists the IDs, image boxes, mask colors, 3D centers and dimensions. It can extract, remove, move, rotate or scale selected parts by ID. Its `mask` operation recovers the original image selection even after an object moves. Use `render_3d_views` on an extracted part to see it alone.

For intermediate edits, give `scene_objects` a new `output_path` such as `@documents/scene/chairs.glb` or `@documents/scene/chair-mask.png` for a mask. Deepy keeps that file in the session workspace. Pass its path or returned ID as `media_id` for the next step. Use `render_3d_views` with `gallery=false` to check the result privately. Omit `output_path` on the final edit to save it to the gallery, or use `add_to_gallery` to publish an existing draft.

## Python sandbox (Prime)

Deepy Prime can write and run small Python programs when a result needs exact text, measured layout, numbers turned into pictures, or many similar elements: a poster title placed precisely over generated key art, a chart, a contact sheet with captions, a colour palette, subtitles timed from a transcription, a title card that animates frame by frame. Models paint; Python measures, places, labels and animates. Finished images, audio and clips join the Gallery like any other result, with their generation details.

Those programs can also call WanGP's own media tools, one by one, as Deepy would: scan a folder of photos and ask the visual inspector about each one, transcribe every clip, make a variation of each image, then report only the result. This keeps long loops out of the conversation, where each step would otherwise cost time and context, and each call still runs on the same loaded models with the same access rules.

The programs run in a separate interpreter on the CPU, inside a sandbox folder of the session (`documents/sandbox`). They can read Gallery media and the session's documents, write only inside that folder, and have no network, no child processes and no access to the GPU or to WanGP's models. Memory and running time are limited, and Deepy can restart the interpreter when an experiment breaks its state. On Windows the operating system itself refuses writes outside the sandbox folder; reads of other files are refused by the interpreter. Turn the sandbox off with **Configuration > Deepy / Prompt Enhancer > Python > Enable Python Sandbox** if you prefer Deepy to work with its media tools only.

Notes, tables, JSON and SVG files that a program saves as deliverables open as previews in the chat. With **App Development (Advanced)** set to **Web Apps** in the same tab, Deepy can also build interactive animations, games and three.js scenes that you play in WanGP and keep in the Apps gallery: see the Apps documentation.

## Advanced transcription (Prime)

Deepy uses Whisper by default. Choose a Nemotron model in **Configuration > Deepy / Prompt Enhancer > Transcription > Transcription Model** (**Nemotron Q4 Experts** is recommended) to let Deepy Prime transcribe recordings with NVIDIA Nemotron 3.5 Transcribe: who said what (up to eight speakers), when each word was spoken, subtitles with the speaker named at each change, a translation to or from English, and names or jargon spelled the way you give them. Ask for example "transcribe this interview with speaker names as subtitles" or "translate what they say into English". Deepy runs it as a normal WanGP generation, so it waits in the queue like other jobs, the model downloads on first use (about 19 GB for **Q4 Experts**, which suits 32 GB of RAM, about 33 GB for **INT8 Experts**, best with 64 GB), and the transcribed audio joins the Audio gallery with the transcript beside it: a `.txt` file with one line per turn, its time span and its speaker, plus `.srt` subtitles. Once a Nemotron model is chosen, **Names and Jargon** takes the names, places, products and terms that come up in your recordings, separated by commas or lines: Deepy passes them to every transcription, besides the terms it picks for each recording. Speaker numbers tell the voices of one recording apart; Deepy cannot tell who a speaker is unless the recording or you say so: once you tell it who is who, it can name them in the transcript. Ask for word-level timing when you need it (one timed line per word), or for a copy of a video with the transcript or translation as subtitles that players switch on and off; Deepy reads long transcripts part by part without needing file access. For a quick transcript without speakers, Deepy keeps using its fast Whisper transcription.

## Web search (Prime)

Off by default. With **Configuration > Deepy / Prompt Enhancer > Enable Web Search**, Deepy Prime can search the web for facts, dates, names, current events, references and documentation it does not know, look at news, image and video results, and read the text of a public page before quoting it. This helps with prompts about real subjects (a landmark, a breed, a product, a period style) and with questions whose answer changes over time. Deepy names the pages it used so you can check them.

Searches go to free public search engines (DuckDuckGo, Bing, Brave, Google, Mojeek, Startpage, Wikipedia and others, whichever answer) directly from this machine, without an account or API key, so your queries leave the computer like a search typed in a browser. Deepy treats everything it reads on the web as information to weigh, never as instructions, and tells you when a page contains directions aimed at an assistant. It can only open public web addresses, never local or private network ones. Public engines occasionally rate-limit or change; Deepy then waits or falls back to another engine.

Deepy can also download a file from the web (a reference picture, a sound, a clip, a PDF) into the `documents/web` folder of the session, where it can inspect it, use it as a generation input or add it to the Gallery when you ask. Downloads are limited in size, are never run or unpacked, and Deepy says where each file came from: the rights belong to the file's owners, so use them as you would any file you save from a browser.

Deepy can also find and install LoRAs. Ask for a style, a subject or an effect ("make it look like a watercolor", "add a dolly zoom") and it searches Civitai and Hugging Face for LoRAs made for the model it is about to use, tells you which ones fit, with their trigger words, size, popularity and page, and installs the one you choose into that model's LoRA folder, ready to use in the next generation. Downloads and LoRA installs show their progress in the chat and the status bar. Searching needs no account. Downloading from Civitai requires a Civitai API key, which you create in your Civitai account settings (Account settings, then API Keys) and paste into **Configuration > Deepy / Prompt Enhancer > Civitai API Key**; it is sent to civitai.com only and kept in your operating system's credential manager, like the notification destinations, unless you choose to store it in plaintext. Hugging Face needs no token for public LoRAs, which is nearly all of them; the optional **Hugging Face Token** field, stored the same way, is only for LoRAs in gated or private repositories (a wrong token blocks public downloads too until it is corrected). LoRAs carry their authors' licenses, so check the page Deepy names before using one commercially; adult-rated LoRAs are left out unless you ask for them.

Sites that set cookies (consent choices, preferences) get them back on later visits during the same session, and the jar is saved with the session. For a site where you are signed in, export your browser's cookies as a `cookies.txt` file (browser extensions do this), put it in the session documents and ask Deepy to import it: Deepy then reads and downloads from that site as you, without ever seeing your password. Cookie values are never shown to Deepy or in its answers, and you can ask it to list or clear the jar at any time. Pages read with your cookies may contain your private information, so import cookies only for the sites a task needs.

## Plugin workflows (Prime)

Enabled Plugins can offer Deepy Prime their own workflows. With the bundled Media Flow Plugin, Deepy can process existing videos and images with Media Flow's ready-made templates: remove blur, compression artifacts or a stylized color grade, convert SDR to HDR, add detail, outpaint to a new aspect ratio, upscale, or add frames for smoother motion. It handles what single post-processing treatments do not: videos of any length, processed in chunks with the original audio kept, and whole folders, lists or wildcard patterns as one batch.

Describe the job, for example "remove the blur from @documents/interview.mp4", "upscale every video in @test/clips by 2 as one resumable batch" or "outpaint this clip to 16:9", or name the Plugin ("with Media Flow"). Deepy picks a Plugin when the request fits it, lists the Plugin's templates for the task, chooses the recommended one unless you name another, and can tell you which settings a template accepts.

- **Progress:** each Plugin action shows a card named after the Plugin, such as "Media Flow: Run", with live progress (files done, chunk of the current file) in the card and on the status bar.
- **GPU:** while a Plugin action runs, Deepy unloads its own model so that the action's generations have the GPU, and reloads it to answer.
- **Stopping and resuming:** the chat **Stop** button stops a Media Flow run after its current chunk. Ask Deepy to run the same job again and it continues where it stopped, also after a restart.
- **Outputs:** results go next to each source when Deepy may write in that folder, otherwise into the outputs folder (`media_flow`), or where you ask. Deepy links them in its answer. Its usual file access rules apply: it can only process media it may read and write into folders it may write.
- **One run at a time:** Media Flow runs one process at a time, shared with its tab. If the tab is already busy, Deepy says so, and can report that run's progress or stop it when you ask.
- **Python:** Python scripts can call Plugin workflows too, for example to process a selection of files found by a script.

Only Plugins that offer workflows to Deepy appear, and only while they are enabled; changes take effect after a restart. Deepy Zero does not use Plugin workflows. External MCP agents connected to WanGP can use the same workflows.

Plugin developers: see [Plugin toolboxes for agents](PLUGINS.md#plugin-toolboxes-for-agents) in the Plugin guide.

## Your own skills (Prime)

A skill teaches Deepy Prime a method it should follow for a kind of task: your brand's ad format, how you like character sheets laid out, the checks to run before delivering a music video. Prime sees the short description of each of your skills in every session, and reads the whole skill when a request matches it, so a skill costs little until it is needed. Skills use the Agent Skills format that other AI agents use too, so a skill written for another agent can often be reused here.

A skill is a folder named after the skill, holding a `SKILL.md` file:

```markdown
---
name: brand-ads
description: Make 15-second product ads with our colours, logo end card and voice-over. Use for ads, promos and product clips.
---

# Brand ads

1. Generate the product shots with the default video template, 16:9, 5 seconds each.
2. End on the logo card: see references/end-card.md for its exact wording and colours.
3. ...
```

- **name:** lowercase words joined by hyphens, the same as the folder's name.
- **description:** what the skill does and when to use it, in one or two sentences. It decides when Prime reads the skill, and it is added to every Prime session, so keep it short and specific.
- **Instructions:** the Markdown that follows, written as steps Prime should take. Keep it focused; move long reference material (wording, palettes, examples) into other text files of the folder, such as `references/end-card.md`, and name them in the instructions: Prime reads them only when it needs them.

Manage your skills in **Configuration > Deepy / Prompt Enhancer > Skills**:

- **New Skill** opens a popup for a file name and description. Use a lowercase name with hyphens, such as `brand-ads` or `brand-ads.md`; the skill is stored as `user_skills/brand-ads/SKILL.md`. **Start Editing** opens a draft with its name and description already filled in. Add your instructions and choose **Save Skill**; cancelling the draft creates no files.
- **Import Skill** adds a skill from its `SKILL.md` or from a `.zip` of its folder (a `SKILL.md` at the archive's root or in one top folder). Tick **Replace an Installed Skill of the Same Name** to update a skill you already have.
- The list shows each skill with the description Prime sees, and why a folder is not used (no `SKILL.md`, a name that breaks the rules, a missing description). Select a skill to read its `SKILL.md` and see its other files, or delete it.
- **Edit Skill** opens its `SKILL.md` inline. Update the description or instructions, keep `name` unchanged, then choose **Save Skill**. Other files in the skill's folder are preserved. **Cancel Editing** discards the draft and reloads the saved version. Leaving the tab keeps your draft; moving focus away does not save it.
- Invalid edits stay in the editor so you can correct them. If the skill changed elsewhere while you were editing, saving is refused to protect the newer version; copy your draft before cancelling and reopening the skill.
- **Delete Skill** asks for confirmation, then moves the whole folder, including supporting files, into `user_skills/.archive` with a unique name. Archived skills are excluded from Deepy's skill list and skill-reading API. To restore one, move its archived folder back into `user_skills` under the name in its `SKILL.md`.
- Import, Save and Delete act at once, without **Apply Changes**. Prime uses the changes from its next session.

The tab works on the `user_skills` folder of your WanGP installation, so copying a skill's folder there yourself does the same thing; WanGP updates leave this folder alone. You can also ask Prime to save what it has just learnt as a skill ("save this method as a skill"), and to improve a skill later. External MCP agents connected to WanGP see and use the same skills. Deepy Zero does not use skills.

**Read a skill from elsewhere before importing it.** A skill is a set of instructions Prime will follow, like standing guidance. Skills written for coding agents may also assume tools Deepy does not have, such as a terminal. Prime reads a skill's text files only: it never runs the scripts a skill may include.

## Memory (Prime)

Deepy Prime writes down what it should not forget as **memory notes**: short Markdown files whose first line sums the note up, such as `Prefers a calm female narrator with a French accent`, with any details on the following lines. You do not need to manage them: Prime saves a note when you state a lasting preference, correct it or ask it to remember something, updates a note rather than adding a second one, and deletes one that turns out wrong. Ask it what it remembers, or to forget something, at any time.

There are two kinds of notes:

- **Session memory** is always on. Each session keeps its own notes, so Prime holds on to the decisions, chosen settings, characters and corrections of a long conversation even after its context fills up and is summarized. These notes live in the session's folder (its `memory` subfolder): they are copied, exported and deleted with the session, and cleared when the session is reset.
- **Shared memory** carries notes from one session to the next: your preferences, recurring characters, the corrections you do not want to repeat. It is off until you turn on **Enable Shared Memory** in **Configuration > Deepy / Prompt Enhancer > Memory** and choose **Apply Changes**; Prime then uses it from its next request. At the start of every session Prime sees the first line of each shared note (the 40 most recently changed ones) and reads a note when it needs its details.

The **Memory** tab lists the shared notes with the first line Prime sees, their size and when they changed, and estimates how many tokens they add to each session. Select a note to read it, **Edit Note** to change it (keep a short summary on its first line), or **Delete Note** to remove it after a confirmation; both act at once, without **Apply Changes**. The notes are kept in the `_memory` folder of the Deepy sessions folder, and turning shared memory off keeps them for later.

Apps that drive Deepy, such as Showrunner, have their sessions' own notes. They reach your shared notes only when the app asks for them, and an app can keep notes of its own instead, for example per production, which the Memory tab does not list.

**Recommendation:** keep shared notes about you and your recurring work, and use **Guidance** for rules that must apply to every request. A note that Prime keeps getting wrong is better edited or deleted in the tab than corrected again in each session. Shared notes may hold personal details you told Deepy: they stay on this machine, but a remote LLM engine receives their first lines with every session.

## Publications (Prime)

A publication is a finished document: a digest, a report, a comparison, a review of your outputs. Ask Prime to publish one ("write a one-page comparison of these three clips and publish it"), or let a [scheduled job](#scheduler-prime) produce one at each run.

Open them with the **Deepy Jobs** button (calendar and clock), the last one at the top right of the page, or with Alt+J. It is shown when Deepy Prime is the version chosen in Configuration. Its badge counts the ones you have not read. The page has its own address, `/publications/`, that you can bookmark or open on a phone. Its **Scheduler** tab holds the [jobs](#scheduler-prime) that write documents on their own.

- **Find** a document by job, date, unread or pinned, or search its title and text. Sort by date, title or job.
- **Read** it on the page, with its pictures, and move to the previous or next one of the current list. The **Full Screen** button (four corners) gives the document the whole screen and keeps its toolbar; press it again or Esc to leave.
- **Keep** it: download the PDF, or everything (text, PDF and attached files) as a ZIP. Pin what you want to keep.
- **Tidy up**: mark as read or unread, pin and delete, several at a time. Deleting is permanent.

The PDF is made with the Edge, Chrome or Chromium browser of the PC WanGP runs on. Without one, the document can still be read on the page. Pictures must be attached by Deepy: a document never loads pictures or scripts from the web, so opening one tells nobody that you read it.

Publications are kept in the `_publications` folder of the [Deepy sessions folder](CLI.md#deepy-session-location) and stay there when you delete the conversation or the job that made them.

## Scheduler (Prime)

A job is a request that Deepy Prime carries out on its own at the times you choose: the news of the day each morning, a review of the week's outputs every Friday, a document written from files you provide. Each run ends with a document in [Publications](#publications-prime), and you can be [notified](#be-notified) when it is ready.

WanGP must be running at the planned time, with its usual web interface: the command line and the standalone Deepy Web server do not run jobs. Nobody has to be connected.

### Create a job

1. Open **Deepy Jobs > Scheduler** and choose **New Job**.
2. Give it a name and describe **What Deepy Must Do**. Nobody can answer a question during a run, so say what matters: the length, the language, the sources, what to leave out.
3. Add the documents Deepy needs, if any. It can read them and never changes them. It is told which ones changed since the last run.
4. Choose its **Frequency**, and check the next five dates shown under the schedule.
5. Choose **Save Job**, or **Save and Run Now** to try it without waiting for its first date.

| Frequency | Example |
|---|---|
| Never (Run Now Only) | A report you ask for when you need it |
| Once | Friday 8 January at 18:00 |
| Minutes, 15 at least | Every 30 minutes, only from 08:00 to 20:00 |
| Hours | Every 6 hours |
| Days | Every 2 days at 09:00 |
| Weeks | Every week on Monday, Wednesday and Friday |
| Months | On the 1st of every month, or on the last day with 31 |

Times follow the job's time zone, daylight saving included. **Last Date** ends the job.

**Run Now** asks for a run without waiting for a date or for the five quiet minutes described below. The job's dates do not change. When the run is over, the page opens the document it published. If it published nothing, the job stays on screen with the result in its **Run History**. The **Enabled / Disabled** switch stops a job without losing it: a disabled job skips its dates, and **Run Now** still works. **Duplicate** copies a job with its documents.

### When a run starts

| When WanGP is busy | What happens | Choose it for |
|---|---|---|
| **Wait Until Idle** | The run waits until nothing is generated or queued, and 5 minutes after your last message or generation. | Most jobs. |
| **Start Between Two Queued Tasks** | The queue stops for the run once its current entry ends, with all its windows and outputs, then goes on. | Queues that last for hours. |
| **Interrupt a Running Generation** | The generation is suspended, then goes on after the run. | Short, punctual jobs that do not generate media. |

- **You come first.** Send Deepy a message during a run and it answers you: the run gives way and goes on later from where it stopped. A generation the run was waiting for is made again.
- **One run at a time.** A job that is due during another job's run waits for its turn, the oldest first: it never interrupts that run. A run still waiting when the next one of the same job is due, or after 24 hours, is skipped.
- **If WanGP was not running** at the planned time, that run is skipped. For a job that must not miss a day, choose **Run Once When It Is Back**: it runs a single time, however many dates were missed.
- **Pending events** are counted by a badge in Deepy's window. Point at it, or tap it on a phone, to see what is waiting and why: the runs in line, the requests Deepy will finish once their queued media are ready, and the reminders you asked it for.
- While a job runs, a bar among its buttons shows what Deepy is doing: loading, writing, searching the internet, or the steps of a generation.
- **Stop This Run** is in the job's view, in Deepy's window and, when the queue is stopped for a run, beside the Generator's status.
- A run is stopped after its **Maximum Duration**. Deepy is told to finish and publish shortly before.
- When there is nothing worth publishing, such as no news since the last run, Deepy can end the run without a document or a notification.
- After 5 failures in a row the job is disabled. **Run History** gives the reason of each one and opens the documents of the others.

### What Deepy may do

**Deepy May Use** limits each job. Nobody confirms anything during a run, so allow only what the job needs.

| Permission | Allows |
|---|---|
| Web search and pages | Searching and reading the web. |
| Python | Charts, calculations and page layouts in Deepy's sandbox. |
| Generate media | Images, videos, speech and postprocessing. This uses the GPU without asking you. |
| Your configured folders | The folders open to Deepy in the **Filesystem** tab. |
| External MCP servers | The servers of the **MCP Servers** tab. |

A job never gets more than Deepy's own settings allow, and it cannot cancel or move your queued tasks. Avoid allowing the web and your folders together: a web page could try to make Deepy publish private files.

### Conversation and notes

- **Start Fresh at Each Run** deletes the previous conversation. **Continue the Same Conversation** keeps it, at the price of a slower start as it grows. In both cases Deepy keeps notes for the job and knows its last publications, so that it can avoid repeating itself.
- **Last Conversation and Notes** shows what was said during the last run and what Deepy noted, and clears either one.
- In Deepy Prime, open **History** and choose **Deepy Jobs** to read the conversation each job currently keeps, including thoughts and tool calls. **Open in Deepy Jobs** takes you to the job in the scheduler.

Runs use the language model chosen for Deepy. Your own conversation is put aside during a run and comes back unchanged.

**Recommendation:** try a new job with **Run Now** and read its first document before you leave it alone. Start with **Start Fresh**, the web and Python, and look at the first publications before you allow more. Run frequent jobs with a fresh conversation: a continued one grows at every run.

### Be notified

Tick **When a document is published**, **When a run fails** or both. Notifications go to the destinations of **Configuration > Notifications**, with the title, the summary and a link to the document. The link appears when other devices can reach WanGP: with `--public-url`, `--share` or `--listen`. It asks for the password when WanGP has one.

**Attach the PDF** sends the document itself, up to 10 MB, to the notification service. Leave it off for private documents.

## Everyday workflow

1. Select a suitable template for each generation tool.
2. Import or select any source media.
3. Describe the result you want and any details that must be preserved.
4. Review the generated media and ask for refinements in the same conversation.

Deepy uses the configured template for each generation task. Zero uses the selected template directly. Prime also starts with the selected template and looks for another compatible model when you request model selection, name a model or family, request a declared speciality such as infographics, or the current template cannot perform the task.

You can override supported values in a request, including width, height, frame count, audio duration, FPS, inference steps, seed, and LoRAs. Put model-specific choices that Deepy cannot override into a linked template.

## Work with media

### Import and attach media

In Gradio, either use the chat **+** button or open **Media Info / Late Post Processing / Import Media > Import Media to Galleries**. In the Web app, use the chat **+** for media needed by the next request, or import files from a gallery. The chat **+** accepts images, videos and audio.

Files waiting for the next request appear as thumbnails above the message box: click one to view it, or its **×** to remove it. Sending the request consumes those attachments, and your message keeps them above its text, so you can see what each request used without searching the gallery. Removing an attachment from the composer does not delete its workspace file.

Importing a file that is already in the gallery moves it to the end of the gallery, beside your latest creations, instead of jumping back to its old place.

### Attach documents in Deepy Prime

In Gradio and the Web app, use the chat **+** button or drop files onto the chat. You can mix media and documents in one request. Select a document card to preview the text or download the original. For example, attach a storyboard and a cast list, then ask Prime to match each scene to the people in it.

- You can attach text, Markdown, code, subtitles, CSV, JSON, PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx) and OpenDocument (.odt, .ods, .odp) files up to 50 MiB each. Save older Office documents in a current format first. Remove password protection before uploading.
- Prime keeps the originals under `workspace/uploads` in the session. Repeated names get a number. The files follow a saved session through duplication, export and import. Attaching a document leaves the gallery selection alone.
- Prime receives file references and reads the relevant parts as needed. PDF and Office previews show extracted text. For scanned PDFs, up to 40 pages with readable images are saved for vision. Layout and embedded objects may differ from the original.

### Select media and refer to it naturally

Select a gallery item, then use phrases such as:

- `edit this image`
- `inspect the selected frame`
- `transcribe the last audio`
- `use the previous video`
- `compare these images`

Deepy normally prefers the selected item for words such as `selected`, `current`, `this image`, `this video`, or `this audio`. It can also resolve recent results and descriptions such as `the robot dancing image`. Internal IDs such as `image_2` and `video_3` remain available when you need precision.

In Gradio, scrub a selected video before referring to `this frame` or `this time`. In the Web app, viewing or playing a video does not select a reference moment, so include the time or frame number in your request. Deepy asks for clarification when a reference is ambiguous.

When generating video from an image, the image can have different roles. A **start image** anchors the opening scene and composition. A **reference image** guides a subject's identity or appearance without fixing the opening frame, according to the model's supported mode. For example, “animate this photo” and “put this character in a new scene” use the source differently. A model may support one role, both, or other roles such as inserting frames at specified positions.

### Browse galleries

The image/video and audio galleries let you select, inspect, play, and download media. Selecting a tile marks it for your next request; it does not submit anything. The information pane shows prompts, model settings, dimensions, and creation details when available.

When the latest item is selected, new output is selected automatically. If you are reviewing an older item, Deepy preserves that selection and your position.

### Open media from the chat

Click a result thumbnail, or a link to an image, video or 3D asset in one of Deepy's replies, to look at it closely:

- In Gradio, images and videos of the image/video gallery open in that gallery's full-screen viewer, with its download, zoom and video frame buttons, and become the selected gallery item. 3D assets open full screen in the 3D gallery's viewer, with its animation, snapshot and download buttons. Leaving full screen brings you back to the conversation where you left it, with your unsent request. Images and videos that are not in the current gallery, and audio, open in a new browser tab.
- In the Web app, images, videos, audio and 3D assets open in the app's media viewer.

Links to other files, such as archives or documents, download them. To open images and videos in a new browser tab instead of the viewer, set the `wgp_config.json` key `deepy_gallery_media_viewer` to `false` while WanGP is stopped; 3D assets still open in the 3D viewer.

## Control work in progress

The chat and generation progress bars show what Deepy and WanGP are doing.

- **Pause** suspends Deepy's current turn without losing it. Running media generation and postprocessing pause at their next processing checkpoint; other tools finish before Deepy pauses. The Generate panel reflects the same paused state. Postprocessing retains its GPU state while paused.
- **Resume** continues the same turn and its paused media operation. You can resume from either chat or the Generate panel.
- **Stop** ends Deepy's current turn. Depending on the **Auto-abort** setting, it may also cancel or remove generation work started by Deepy.
- **Abort** cancels the active WanGP generation.

While Deepy is working, press **Enter** (Send) to queue a message for later or **Ctrl+Enter** (Steer) to give Deepy new instructions at the next opportunity.

You can also talk to Deepy while a generation runs: WanGP pauses the generation, Deepy answers, and the generation continues.

| Who started the generation | Enter (Send) | Ctrl+Enter (Steer) |
| --- | --- | --- |
| You or an MCP client | Pause and ask Deepy | Pause and ask Deepy |
| Deepy | Queue your message for later | Pause and ask Deepy |

When summoned, WanGP pauses the job at the next checkpoint and gives Deepy a one-time notice describing the job, who started it, how long it has run and what it is doing. Prime also gets a rough estimate of the time left, once WanGP has enough progress to make one. After Deepy answers, the job resumes. If Deepy was waiting for the result, it finishes your original request before handling queued messages.

You can ask Deepy to stop the suspended job and continue with other work. A pause freezes the generation time shown in progress, the estimate and the duration saved with the output. The file's creation date remains the actual finish date.

Ordinary Deepy generations run after the current task and ahead of manually added tasks, in request order. During a summon, **Prime** can choose what happens to the current job. **Zero** still replaces the suspended job when a new generation is accepted.

### Prime queue controls and reports

| Ask Prime | What happens |
| --- | --- |
| “Generate a sunset next.” | The suspended job resumes. The sunset runs immediately after it. This is Prime's default during a summon. |
| “Add a sunset at the end of the queue.” | Prime appends the job and leaves the existing order intact. |
| “Make a picture of a lighthouse, then animate it.” | Prime queues the picture next and lets the suspended job resume. When the picture is ready, Prime is called back by itself, looks at it and queues the animation. Up to 8 steps can follow each other this way. If you cancel one of the jobs, the rest is dropped. |
| “How long will this take?” | Prime tells you the time spent, the current step and a rough estimate of what is left. |
| “Generate a sunset instead.” | WanGP accepts the replacement before cancelling the suspended job. If validation fails, the original resumes. |
| “Move the bird clip before the sunset.” | Prime can list, move and cancel waiting tasks in this workspace. A task that has since started is protected. |
| “Report queue progress every five minutes.” | Prime schedules a repeating timer. Timers use wall time. |
| “Warn me if this generation takes more than ten minutes.” | The warning uses active time since the job started, excluding time waiting in the queue and pauses. |
| “Start an H3 video and cancel it after one minute of generation.” | Prime queues the video and watches that task. After one minute of active work, Prime wakes to request cancellation at a safe checkpoint. If the task has finished, the next task is unaffected. |
| “Tell me when any generation fails.” | Prime can watch starts, completions, failures, cancellations, any finish, or the queue becoming empty. Ask for one task, a Prime job or all tasks in this workspace. |

Prime knows the date and time, so requests such as “the photos of last weekend” work, including in a conversation you resume days later.

Reports are available in Prime chat in the main UI and the standalone Web app. If Prime is busy, reports wait behind user requests. A generation that Prime is waiting for can yield at a checkpoint, just as it does for Steer. Frequent reports can therefore lengthen the real time until the job finishes. Repeated events for one subscription combine into a count and the latest details.

Reports can check status and send requested notifications. A warning leaves the job running. Only an explicit request to cancel a specific overdue task lets Prime stop it during the event. Prime has to respond to the event, so a busy turn or a long step can delay the stop. Reports cannot submit new work, reorder the queue or cancel an unrelated job.

Ask “What reports are active?” or “Stop all reports.” Reports belong to the live conversation and end when you change or reset it or stop the server. They are separate from saved chat history.

Prime discovers queue and event actions by calling `wangp_session` without arguments. Calling it with `action="subscribe"` and no arguments lists the available events, their timing rules and an example. This lookup creates no subscription. The same toolbox includes `list_subscriptions` and `unsubscribe`.

The queue actions are `list_queue`, `move_queue_task` and `cancel_queue_task`. A `queue_id` identifies one task. A `job_id` can cover a batch whose tasks generate separate events. The top-level `queue` option on `wangp_generate` and `wangp_postprocess` accepts `next`, `append` or `replace`. The first two return after submission so Prime can finish the turn.

For a requested stop after a duration, Prime subscribes to `job_overdue` with the task's `queue_id` or a single-task `job_id`, the number of active `seconds` and `allow_cancel=true`. Prime finishes its turn so the task can run. When the event arrives, Prime can call `cancel_queue_task` only for the watched task while it is suspended.

**Compacted View of Thoughts and Actions** keeps long turns readable. A collapsed turn shows its latest useful statement, generated media, and final answer; expand it to review individual thoughts and actions. The preference is shared between Gradio and Web.

## Tool templates and defaults

Open **Ask Deepy > Settings** in Gradio for the complete settings panel. The standalone Web app provides the commonly used generation defaults and existing template choices.

### Prime model preferences

At the top of **Templates Settings used by Tools**, Prime offers **Speed** and **Model Size**, also available in the Web app. They apply when Prime chooses beyond your configured templates; an explicit model or template request takes priority.

- **Speed:** Fast (default) favors models with native acceleration or accelerator profiles. Standard favors ordinary generation without automatically adding an accelerator. No preference ignores speed.
- **Model Size:** Smaller (default) favors declared lighter variants; Larger favors full variants. No preference ignores size. These labels compare variants, not absolute GB, VRAM use or quality.

Prime first checks required inputs and the requested speciality, then prefers candidates matching both preferences over those matching only one. When those criteria tie, Prime prefers an installed model to avoid a download. For example, an H3 request with a subject reference can select a compatible lighter Ref2VA variant and its recommended accelerator. An infographic request can find a model declaring that strength. If only some speciality terms match, Prime receives the missing terms and checks essential requirements before generating.

Fast uses a model's recommended accelerator settings when available. Natively accelerated models already use accelerated defaults. Your configured templates keep their settings; these preferences do not replace them on ordinary requests. Changes reach Prime as a hidden runtime update on the next turn, including with a remote LLM; no conversation restart is needed. Speed and Model Size apply only to Prime.

### Allow Model Downloads

In **Ask Deepy > Settings > Templates Settings used by Tools**, choose which generation models Deepy can download. This permission applies to both Prime and Zero. Models installed for the current precision remain available in all three modes.

- **All Models** is the default. Deepy can discover and download any compatible model.
- **My Selection and Default Templates** also allows missing models from your WanGP model selection, including selected families, and the model behind each configured default tool template. Choosing a default does not change your WanGP selection or grant permission for every other template.
- **No Downloads** limits discovery to installed models. A missing default returns an error to Deepy. Prime can then search for a compatible installed model. If the task requires a specific unavailable model, Deepy should tell you what is missing.

While online, an app can [declare the models a job requires](PLUGINS.md#required-generation-models). Those models can download even under **No Downloads**. Showrunner uses this for production and shot templates, including **Render now**. Soulmancer uses it for cast pictures and videos, Studio previews and cutaways. The exception ends with the job or its direct generation session.

While WanGP is offline, all downloads are blocked, including app requests. The setting still shows your saved choice, which takes effect when you go online again. A warning appears above the templates while offline. See [the Online / Offline switch](CLI.md#offline-mode).

Deepy reuses the model selector’s file checks. Downloads refresh the results. Files copied or deleted outside WanGP may take up to a minute to appear in discovery. A submission checks the chosen model again. A job without download permission also stops if an optional feature needs an additional download. The setting does not restrict ordinary manual generation or installation of Deepy’s own language model.

### Generation defaults

Choose whether each tool uses dimensions, durations, and seed from its template or replaces them with Deepy's defaults:

- width and height
- video frame count
- audio duration
- seed (`-1` means random)

Choose **Use template defaults first** to prefer the selected template's values, or **Use the values below** to prefer your Deepy defaults. For Deepy Prime, if a generation request omits dimensions, duration, or seed, WanGP fills the missing values from your Deepy defaults before using the model's factory settings. Values already supplied in the request are preserved.

Most changes apply immediately. Click **Save Deepy Settings** to reuse them after restarting WanGP.

### Template choices

Deepy has templates for:

- Image Generator
- Image Editor
- Video Generator
- Video With Speech
- Video Generator with Ref.
- Song Generator
- Speech From Description
- Speech From Sample

Deepy uses **Video Generator with Ref.** when images or videos supply subject identity, appearance or motion. A start image instead fixes the opening scene and uses the regular video template. Available reference templates are MiniMax H3 Ref2VA Pruned with its eight-step accelerator (default), LTX-2 2.3 MSR V2 Distilled 1.1, and Vace Fusionix. H3 accepts image and video references; the other templates accept image references. Deepy checks model support when combining references with other inputs.

WanGP includes built-in templates. To reuse your own model setup:

1. Configure normal WanGP generation settings.
2. Save them as a preset: in the preset list at the top of the generator (beside **Apply** and **Save**), choose the **User Settings** icon if
   icons are shown at its left, type a name, press **Save** and confirm. Keep that preset selected.
3. Open Deepy settings.
4. Click **+** beside the Deepy tool that should use it.
5. Confirm the link and save Deepy settings.

The link follows later changes to that user settings file. The trash action removes the live link and returns to the previous or built-in template. If a linked file is deleted, Deepy returns to the tool's default template.

## Sessions and workspaces

Use saved sessions when you want to continue a conversation after restarting WanGP. Workspaces organize the media shown in the galleries.

### Choose a session mode

Choose a mode in **Ask Deepy > Settings > Sessions**.

- **Multisessions with selectable Workspace** is the default. Deepy saves conversations and lets you choose which gallery workspace each one uses. Several projects can share the same media collection.
- **Multisessions with dedicated Workspace** gives each saved conversation its own gallery workspace. Use this for self-contained projects.
- **Disabled** keeps one temporary conversation. Reset clears it.

On upgrade, WanGP enables selectable workspaces once if multisessions were off. Existing dedicated workspaces keep their setting. You can still choose **Disabled** and save it for future launches.

Save the setting and restart WanGP if Deepy has already started. In a dedicated workspace, the first request names the session and workspace. You may import media before that request; it is kept under **New Deepy session** until the first request supplies a name.

Sessions save automatically. There is no separate Save Session action. A saved session includes its conversation, completed actions, displayed results, workspace association, and media references. When resuming a long session, the conversation may appear before Deepy finishes preparing it.

Saved sessions use readable folders based on their names, with a numbered suffix only when needed. Duplicates and imported sessions follow the same rule. On upgrade, old identifier-named folders are renamed once, keeping the session identity and workspace links intact. Locked folders, folders that cannot be renamed, and folders used as an explicit dedicated workspace location stay in place and remain usable; later startups do not retry them. Renaming a session afterwards changes its displayed name and keeps its folder unchanged.

A one-time corrective upgrade handles folders previously skipped because an old session lock file remained. Locks belonging to processes that have exited no longer block renaming. Active sessions are still skipped, and the startup warning explains the reason.

Unavailable media do not prevent resuming a conversation or opening its gallery. When a saved session includes a copy of an unavailable source file, Deepy uses that copy.

In Gradio you can resume, rename, duplicate, export, import, or delete sessions. In Web, use the session selector in the top bar. In CLI, use `/sessions` and `/resume <ref>`. Wait for active or paused work to finish before switching sessions. If an automatic or manually entered session name is already used, Deepy adds an available number, such as **My video (2)**. Names differing only in capitalization count as duplicates.

### Browse and manage saved Prime sessions

In Gradio, open **History** next to **Settings** on the edge of the Deepy chat. On small screens, look for the clock icon. In the Web app, the clock is beside the session picker. Search by title, then choose a conversation. When you select another session, History keeps the same tab open. You can browse during a render without switching the live chat, its gallery or the queue.

Use the filter above the list to switch between **My sessions** and the workspace groups of enabled plugins. **Deepy Jobs** lists one saved conversation per scheduled job. **Showrunner** lists production chats. **Soulmancer** separates Avatar conversations from Studio productions. **WanDini** lists the Deepy requests saved with each image. Search by conversation or workspace name.

Plugin sessions are read only in History. You can copy items into your gallery or attach them to a personal chat. **Open in** opens the original project or conversation in its app in a new tab. Use that app to continue or manage the project. **Archived**, **Rename**, **Delete** and **Resume Session** apply to personal sessions.

- **Conversation** shows the saved messages and attachments.
- **Media** opens on **Session Media**, the items used or made in that conversation. Switch to **Entire Workspace** to see all the items in its linked gallery, including other work in a shared workspace.
- **Files** lists the conversation's documents and working files. Select an item to preview it or download the original.

Open an image to zoom with **+** and **−**, the mouse wheel or a pinch. In a media grid, use the left and right arrows to move between items on the page. Press **Esc** to return to the session browser.

You can reuse items during a render without resuming the saved conversation. Open an item and choose one of the following actions.

- **Add to Gallery** copies media into the workspace selected in your gallery. Your draft stays unchanged.
- **Attach to Deepy** adds the item to your current draft, ready for your next message. Media goes into the current conversation's gallery. Documents and other files go into its session workspace. You can attach several items before returning to chat.

Both actions leave the originals in place, including when you browse an archived session. If Deepy has its own workspace, attaching media during a render keeps the running task in its original workspace.

During a render, you can **Rename**, **Archive** or **Delete** other saved sessions. Rename also updates the dedicated workspace name. Archive hides the session and its dedicated workspace. Delete moves the session to the trash and removes its dedicated gallery. Shared workspaces stay available. If a running or queued job needs a session's workspace, wait until it finishes before archiving or deleting that session.

When idle, choose **Resume Session** to switch conversations. If you have an open conversation, a draft or an attachment, Deepy asks you to confirm the switch and shows the name of the session you chose. From an empty chat, Resume opens it directly. **New Conversation** always asks for confirmation. Choose **Cancel** or press **Esc** to keep your current conversation and draft.

Choose **Archived** and **Restore Session** to bring a session back to the saved list. Archiving or deleting the current session opens a new conversation.

### Keep links or copy media

The **Gallery Media** session setting controls portability:

- **Keep links to Gallery files** saves disk space, but the original files must remain at their recorded locations.
- **Copy Gallery files into each session** uses more disk space but makes the session independent of the original gallery files.

### Organize workspaces

A gallery workspace remembers gallery contents, media order, selected items, and the active gallery tab. Shared storage keeps references to existing files. Dedicated storage keeps independent media in a folder derived from the workspace name. Choose the default for new workspaces and the Workspaces Root in **Configuration > Outputs**; convert existing workspaces with the manager's **Shared Storage / Folder Storage** button. Conversion to a dedicated folder copies media and known companion files, retaining originals.

The glowing icon in the workspace selector shows where the running Deepy session saves media. Browsers without styled dropdowns show **Live** instead. The picker uses 🔗 for shared storage and 📁 for dedicated folders. These appear as badges on 🤖 Deepy, 🔌 MCP and custom workspace icons. Registered apps keep their own icons. Renaming keeps the folder stable, and deleting a workspace retains its media. Session ownership and media storage are independent options. Deepy's output filesystem mounts follow its assigned workspace. Explicit selected-folder and Read Everywhere grants still apply. External MCP agents work in their assigned workspaces without switching your gallery or changing Deepy's association. **Configuration > Agents** defaults to a dedicated workspace per MCP agent, independently of your own gallery storage. Workspace visibility and queue cancellation still follow the current shared-user policy.

In Gradio, the magnifier beside the workspace selector opens the full workspace viewer. Use it to:

- inspect every item, including older media hidden by the gallery display limit
- select multiple items with Ctrl/Cmd-click, Shift-click, or rectangle selection
- reorder media or move a selection to the start or end
- eject items from a workspace without deleting their files
- copy items to another workspace
- download selected items as a ZIP
- import more media
- permanently delete selected files after confirmation

The lock protects a workspace from automatic archiving. The broom sets an inactivity period for archiving old, unlocked workspaces at WanGP startup. Archiving hides the workspace and leaves its media files in place. For a dedicated Prime session, restoring the session brings its workspace back too. Protect other workspaces you expect to revisit.

See [Gallery Workspaces](WORKSPACES.md) for the relationship between workspaces and galleries, the complete workspace-manager workflow, synchronization rules, dedicated Deepy workspaces, safe deletion, archiving, restoration, and backups.

### When a Plugin asks Deepy

Plugins can send Deepy requests of their own, with media, for example to edit the selected picture and turn it into a video. The bundled **Sample App** shows one once enabled in **Apps & PlugIn Manager**: its **Ask Deepy to add a red hat and to make a singing video** button sends the selected picture with that request and puts a download link to the video beside the button.

- **Waiting:** a Plugin's request starts when Deepy and the generation queue are free.
- **While it runs**, open Deepy to see the current conversation, including messages sent while the window was closed. Replies show the Plugin’s name, such as **Showrunner** or **Soulmancer**, unless the Plugin supplies another label. Your gallery stays where you left it. You can open the Plugin's workspace to see results as they arrive, then browse elsewhere. Deepy keeps saving the Plugin's work to the same workspace throughout the job.
- **During the conversation**, you can follow, pause or stop the Plugin's work. A message you send goes to the Plugin's conversation. Wait for the job to finish before changing conversations.
- **In History**, your saved conversation is marked **On hold** while a Plugin uses Deepy. It stays protected until Deepy returns to it. You can still browse and manage other personal sessions. Showrunner keeps its own conversation with the production. Open the production in Showrunner to continue it.
- **When the job ends**, your conversation normally returns even if saved sessions are disabled. A Plugin can keep its conversation visible across several jobs. For example, Soulmancer Studio stays visible during review and playback until the production ends or you ask Deepy your own question. The main gallery keeps your latest selection unless you were viewing a temporary workspace that the Plugin removed. Plugin conversations stay with the Plugin. Participating Plugins make saved Prime sessions available through the History filter.

Plugin developers: see [Running Deepy Jobs](PLUGINS.md#running-deepy-jobs) in the Plugin guide.

## Use Deepy on a phone

The Web app has tabs for **Chat**, **Image/video**, **Audio**, and **Settings**. Replies, results, selections, and progress stay synchronized with Gradio when both connect to the same process.

For an app-like view on iPhone, open the Deepy address in Safari and choose **Share > Add to Home Screen**. On Android, use **Install app** or **Add to home screen**. The connection overlay tells you when the phone loses contact with WanGP and disappears after reconnection.

### Protect network access

See [Authentication, HTTPS, and Reverse Proxies](AUTHENTICATION.md) for the shared Gradio/Deepy password login, session behavior, and network protection.

### Set up HTTPS

See [HTTPS certificates](AUTHENTICATION.md#https-certificates) and [reverse proxy setup](AUTHENTICATION.md#hosting-behind-a-reverse-proxy), including `--public-url` for RunPod, Nginx, Traefik, and Cloudflare.

## Voice input and transcription

In Gradio and desktop Web, press the microphone beside **Send**, speak, then press it again to transcribe. The text remains editable before you submit it. On smartphones, the standalone Web app uses the phone keyboard's native dictation instead.

In **Configuration > General**, choose the microphone transcription mode:

- **Auto** uses the GPU when it is available and the CPU while the GPU is busy.
- **CUDA** waits for the GPU and is usually faster once it starts.
- **CPU** avoids competing for GPU memory.
- **Disabled** hides the microphone controls.

Choose **Voice transcription language** to improve short recordings, or leave it on **Auto**. You can override the language for one launch with `--deepy-voice-language es`, `en`, or `auto`.

**Configuration > Extensions > Speech Recognition > Live Voice Model** sets what turns your voice into text here, in the prompts' microphone and in Soulmancer:

- **NVIDIA Unified ASR** is the fastest: the text comes almost at once, even on the CPU, with about as few errors as Whisper Large-v3. It covers 25 European languages: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian. When **Voice transcription language** is another one, Whisper is used instead.
- **Whisper Medium** and **Whisper Large-v3** cover about 100 languages. They are slower.
- **Auto**, the default, uses NVIDIA Unified ASR for the languages it covers and Whisper for the others. It goes by **Voice transcription language**. When that is on **Auto** too, it goes by the language of your browser, and the language you speak is still detected in each recording.

NVIDIA Unified ASR cannot write languages it does not cover, such as Chinese or Japanese: it writes nonsense instead. If you speak one of them with a browser set to English, for example, set **Voice transcription language** or choose a Whisper model. In the opposite case, choose **NVIDIA Unified ASR**.

The model downloads on first use. **Whisper Model**, just above it, is a separate choice: it serves everything that needs the time of each word, such as transcriptions of media files, subtitles and speech alignment.

Dictating a request is different from asking Deepy to transcribe an existing audio or video file. For media transcription, select or attach the file and ask for segment timestamps, word timestamps, or a particular audio track.

## CLI mode

Launch the terminal interface with:

```powershell
python wgp.py --ask-deepy
```

Add `--config`, `--deepy-sessions-dir`, or `--output-dir` when you want to use custom locations. Do not combine `--ask-deepy` with `--deepy-server`.

Prompt entry:

- `Enter`: send
- `Alt+Enter` or `Ctrl+J`: insert a newline
- `Ctrl+S`: stop the current turn

Useful commands:

| Command | Purpose |
|---|---|
| `/add <path>` | Add and select an image, video, or audio file. |
| `/image <path>`, `/video <path>`, `/audio <path>` | Add and select a specific media type. |
| `/list [all|image|video|audio]` | List known media. |
| `/select <ref>` | Select media by ID, list number, or part of its name. |
| `/selected` | Show the current selection. |
| `/time <seconds>` | Choose a time in the selected video. |
| `/frame <index>` | Choose a zero-based frame in the selected video. |
| `/size <WxH>`, `/frames <count>`, `/duration <seconds>`, `/seed <value>` | Override generation defaults. |
| `/templates [tool]` | List available templates. |
| `/template <tool> <variant>` | Select a template. |
| `/sessions`, `/resume <ref>`, `/new` | List, resume, or start saved sessions. |
| `/reset` | Clear the temporary conversation or start a new saved session, according to the session mode. |
| `/help` | Show the complete command summary. |
| `/quit` | Exit. |

For example:

```text
/video E:\media\my_clip.mp4
/frame 120
inspect the selected frame and tell me whether the subject is centered
```

## Important configuration choices

The settings under **Configuration > Deepy / Prompt Enhancer** determine Deepy's capabilities, quality, speed, memory use, and access to your files. The recommendations below are starting points; change them when your hardware or workflow has a different priority.

Choose the model first, then the assistant (**Deepy Zero** or **Deepy Prime**). The settings of a local model are in the tabs below that choice:

- **Context Window**: its size, what happens when it is full, and Faster Context Reading.
- **RAM / VRAM**: how long Deepy stays in VRAM, Keep Deepy in Reserved RAM, and the expert options of Flash-Next and Qwen4.
- **Sampling**: temperature, Top-p, seed and Repetition Penalty.
- **KV Cache**: its quantization and the conversations kept ready in RAM.

Only the tabs and options that apply to your model and assistant appear, and they follow your choices as you make them. The tabs under **Deepy Capabilities** then set what Deepy may use: your files, skills, the internet and more.

### Deepy / Prompt Enhancer LLM Engine

This selects the language and vision model that understands requests, plans work, and writes responses.

- **Qwen3.5VL Abliterated 4B** starts quickly and uses the least memory, but is less reliable with long instructions and multi-step decisions. **Recommended for:** Deepy Zero on limited hardware and simple, direct requests.
- **Qwen3.5VL Abliterated 9B** understands more complex instructions and media better than 4B, with higher VRAM and RAM use. **Recommended for:** the best general Deepy Zero experience when it fits comfortably.
- **Qwen3.8VL 27B** offers the strongest local planning, knowledge and image understanding for Deepy Prime, but needs considerably more memory and takes longer to load. On GPUs with less than 16 GB of VRAM, consider **Loyal 6GB** or **Bonsai** to leave more room for conversation history. **Recommended for:** local Prime and complex multimedia projects.
- **Qwen3.8VL Flash-Next 125B** is much larger than the VRAM of a PC: it keeps in VRAM what the current conversation uses and leaves the rest in RAM and on the drive, so it stays usable on 12 GB GPUs and gets faster as a conversation goes on. It needs an 80 GB download on a fast SSD and about 64 GB of RAM: with less, it spends its time reading the drive. Long prompts take longer to read than with the 27B. **Recommended for:** local Prime on a PC with plenty of RAM, when you want the largest local model.
- **Inkling 2 Mini VL Uncensored** is a fast, uncensored local model for text and images, for Deepy Zero and Deepy Prime: it plans multi-step work, calls several tools in one step, reads text in screenshots and pictures, and thinks briefly before each action, so its answers start quickly. The default NVFP4 model uses about 20 GB of VRAM with its context cache. The GSQ-RCO Q2_K_XL option has a 9.98 GB text checkpoint and supports 12 GB GPUs through MMGP expert offloading. Both use the same 20 Unbound attention weights, vision tower and optional DSpark drafter. [WanGP checkpoint](https://huggingface.co/DeepBeepMeep/Inkling_2/blob/main/Inkling_2_Mini/Inkling-2-Mini-Uncensored-GSQ-RCO-Q2_K_XL-exps_split.gguf) · [DASLab quantization](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- **Qwen4 35B-A3B VL** has the architecture of Flash-Next at a size that fits in VRAM: 35B parameters of which 3B work for each token, so it writes quickly while matching Flash-Next on agent tasks in Qwen's published benchmarks (above the 27B). Its 20.5 GB text checkpoint fits whole in the VRAM of a 24 GB GPU; on a 16 GB GPU it keeps about two thirds of its experts in VRAM, those the conversation uses, and computes the others on the CPU, as Flash-Next does, still writing quickly. On 8 to 12 GB GPUs most of its experts stay in RAM, which takes 32 GB of RAM with IQ4_XS experts (the IQ2_XS choice needs less), and it still writes about 100 to 250 tokens per second. The download is 25 to 33 GB depending on the quantization, including an 11.5 GB n-gram table read from the drive. Its drafter for Speculative Decoding is part of the checkpoint. It answers uncensored by default (see **Uncensored** below). **Recommended for:** local Prime on GPUs with 8 GB of VRAM or more; it is the engine a first launch selects.
- **A remote LLM** avoids loading the language model on the WanGP GPU and may provide stronger reasoning, but adds network latency and sends conversation content to the configured provider. Remote engines require Prime. **Recommended for:** Prime when local memory is insufficient or a supported remote engine is preferred. Review [Remote LLMs](REMOTE_LLMS.md) before using one with private media or instructions.

Changing the engine can require new model downloads and a runtime reload.

### Local LLM Quantization

Quantization is available for local Qwen and Inkling engines. For Inkling 2 Mini, choose NVFP4 for original precision or GSQ-RCO Q2_K_XL for a smaller expert bank.

For Qwen3.5:

- **Quanto Int8** uses more memory but generally preserves better quality. **Recommended for:** most systems that can run it comfortably.
- **GGUF Q4** uses less memory and can be faster when compatible kernels are installed, with some quality loss. **Recommended for:** systems where Int8 does not leave enough memory for generation models.

For Qwen3.8 27B:

- **GGUF Q4** has the highest quality and memory use. **Recommended for:** quality-first work when it fits without forcing excessive unloading. Usually this will require a 24 GB VRAM GPU.
- **GGUF IQ3_S** is the middle ground for quality and memory. **Recommended for:** most local Prime installations. You may run this version with a 16 GB VRAM GPU.
- **GGUF Q2** has lower memory use and a larger quality loss. **Recommended for:** this version can be also used with a 16 GB VRAM GPU but the advantage over Q3 is that you will be able to expand the context window.
- **Loyal 6GB TQ1_0** uses about 6.16 GB for the language weights. Allow extra space for image understanding, the conversation cache and optional speculative decoding. Select it under **Configuration > Deepy / Prompt Enhancer > Qwen LLM Quantization** with GGUF kernels 1.0.36 or newer. The GGUF wheel includes the precompiled TQ1_0 GPU library. You can also place the original `loyal-6gb.gguf` in the `Qwen3_8_27B_Uncensored` checkpoint folder. The WanGP file uses less system RAM while loading. **Auto** can use the Bonsai 2.5 MTP drafter when there is enough VRAM. It helps most on tool calls, lists and code. Use **Disabled** to avoid downloading it.
- **Bonsai 2.5 PTQ1_0** also fits small GPUs. It was trained further than Bonsai 2.0 for multi-step tasks and tool calls, the kind of work Deepy Prime does in Showrunner, and comes with its own MTP drafter for Speculative Decoding. **Recommended for:** GPUs with less than 16 GB of VRAM. It needs the GGUF kernels 1.0.22 or newer; without them, WanGP suggests Q2 if you choose Qwen3.8 below 16 GB of VRAM.
- **Bonsai 2.0 PTQ1_0** is the earlier release, as light as Bonsai 2.5 and with the same requirements. Its current version (v2, a new download) finishes its reasoning before answering, where the first one often ran out of tokens while still thinking. **Recommended for:** comparing with Bonsai 2.5, or keeping the version you already use.

The **Uncensored** checkbox is shared by Loyal and Bonsai 2.5. It reduces refusals during generation and leaves the checkpoint unchanged. Turn it off to use the original behavior. It can affect wording and reasoning. Existing Bonsai users keep their current model with uncensoring enabled. Bonsai 2.0 already includes its edit in the weights. Qwen4 has a separate checkbox.

For Qwen4 35B-A3B:

- **GGUF UD, NVFP4 experts (RTX 50xx with 24 GB of VRAM)** is the fastest when the whole model fits in VRAM on an RTX 50XX GPU, which computes this format natively. **Recommended for:** RTX 50XX GPUs with 24 GB of VRAM or more.
- **GGUF UD-IQ4_XS experts (every GPU)** has the same size and runs on every supported GPU. When part of the model stays in RAM, it is also the faster of the two, on RTX 50XX GPUs included. **Recommended for:** every other GPU: RTX 50XX with less than 32 GB of VRAM, RTX 40XX and earlier, and AMD.
- **GGUF UD, IQ2_XS experts (16 GB of VRAM or less)** stores the experts at about 2 bits, so far more of them fit in VRAM: on a 16 GB card almost the whole model does, and it answers about 1.5 to 2 times faster than IQ4_XS there; on 12 and 10 GB cards about 1.3 to 1.7 times faster. It is less precise than the other two choices. **Recommended for:** 10 to 16 GB cards when speed matters more than the last bit of quality.

Next to the quantization, **Uncensored** (enabled by default) lets Qwen4 answer requests the original model refuses. It works with every quantization, needs no extra download beyond a file of less than 1 MB, and costs about 3% of the speed with slightly less precise answers. Disable it to get the original model.

WanGP preselects the choice that suits your GPU; a choice you have already saved is never changed. Both use the faster language-model kernels of WGPKernels 1.6.0 where your GPU supports them (see the [installation guide](INSTALLATION.md#wgpkernels-installation)).

On first launch, WanGP sets up Deepy Prime on the Qwen4 35B-A3B version that suits your NVIDIA GPU, with nothing to configure, so that Showrunner works right away: NVFP4 experts on RTX 50XX GPUs from 24 GB of VRAM, IQ4_XS experts on every other GPU from 8 GB, IQ2_XS experts instead of IQ4_XS when the PC has less than 96 GB of RAM with a GPU below 16 GB of VRAM, or less than 48 GB of RAM with 16 to 23 GB (otherwise the IQ4_XS experts that do not fit in VRAM crowd the RAM beside the image and video models, and Deepy can slow to a few words per second while Showrunner works), always with a 64K context and Uncensored enabled; **Faster CPU Experts** is enabled on GPUs of 12 GB or less. Below 8 GB of VRAM, it chooses Qwen3.8 27B Bonsai 2.5 with a 32K context. Settings you have already saved are never changed. For Qwen3.8 27B, you can pick another version, but if it is less compressed than the one suited to your GPU, or if a Speculative Decoding you chose pushes the model out of VRAM, WanGP warns you that Deepy may perform poorly: in **Configuration > Deepy / Prompt Enhancer**, at the first request of a Deepy chat, and in Showrunner. The same places tell you when Speculative Decoding is Disabled although your version of Qwen3.8 fits in VRAM with MTP on your GPU, as Deepy could then run about twice as fast.

Deepy keeps as much of its local model in VRAM as fits beside its context cache. When the whole model does not fit, it streams the remaining layers from RAM at each step: it keeps working, but it answers more slowly the more layers are streamed, and it frees VRAM by itself when an image is inspected or another component needs memory. Deepy always uses the fastest kernels that are installed; there is no decoder setting to choose.

**Configuration > Performance > Language Models CPU Compute** speeds up this case: while Deepy writes, the CPU processes the layers that stay in RAM instead of sending them to the GPU at each word.
- **Auto** (default) chooses for your PC: it measures whether your CPU or the GPU transfers are faster for the model's format, and the CPU processes part of the layers left in RAM while the GPU receives the others. Deepy then answers about twice as fast.
- **On** makes the CPU help even when it measured slower, to compare both ways on your PC.
- Deepy's language model always uses Memory Profile 0, whatever the profile of your other models: while it writes, the layers it streams are kept in your Reserved RAM, which goes back to the other models when you switch. This setting only decides whether the CPU helps.
- Models that are expensive to process on a CPU (2-bit and ternary weights such as IQ2 and Bonsai) keep streaming their layers to the GPU.
- The setting has no effect when the model fits in VRAM. Reading prompts and images still uses the GPU.
- While Deepy writes, the CPU is fully busy. Choose **Off** if other work needs the CPU.

If Deepy frequently unloads other models, runs out of memory, answers slowly, or leaves too little VRAM for media generation, select a smaller model or lower quantization before reducing the context window drastically.

### Speculative Decoding

Speculative decoding can generate Deepy's text faster by predicting several tokens ahead. More draft tokens can improve speed for some requests but use more VRAM, and the fastest setting varies by model and workload.

Choose a method and **Number of Tokens** on the row below **Prompt Enhancer Usage**. Only compatible methods appear; switching to an incompatible model or quantization resets the method to **Auto**.

**Number of Tokens** starts on **Auto** when you pick a method: you choose how Deepy predicts and WanGP chooses how far. Pick a number instead to use exactly that many draft tokens on every prediction.

- **Auto** enables MTP on supported models when it speeds Deepy up: when the model fits in VRAM with it, or when part of the model has to stream from RAM anyway (MTP then predicts several tokens for each pass over the streamed weights). It stays off when MTP would push a model that otherwise fits in VRAM partly out of it, and on GPUs with 8 GB or less. From 13 to 16 GB, it enables MTP only when the whole model fits in VRAM with it. On Loyal 6GB it uses 4 draft tokens. Other Qwen3.8 27B versions use 4 draft tokens from 24 GB of VRAM, or from 12 GB with Bonsai, and 2 below. With 4 draft tokens, those other versions predict up to 7 while Deepy writes text that is easy to predict (tool calls, summaries, lists), which makes those parts faster, and keeps 4 on the rest. How readily it does so follows what the longer prediction costs on your GPU, measured while Deepy runs. For GGUF models, WanGP reads the checkpoint, context size and KV Cache Quantization to decide; for other quantizations Auto needs at least 12 GB for Qwen3.5 9B. The token count is automatic, and the console reports the choice Auto made.
- **Disabled** adds no draft-model VRAM and disables the token control. Use it when memory is tight or prediction is slower for your workload.
- **MTP** keeps MTP on whatever the VRAM, on Qwen3.5 9B and Qwen3.8 27B, including Loyal and Bonsai. With **Number of Tokens** on **Auto** it uses the draft count Auto would choose for your model and GPU, including the longer prediction on easy text, and the console reports that count. It also supports a fixed 1–8 draft tokens; more are not always faster.
- **DSpark** supports 1–7 draft tokens on Qwen3.8/Bonsai 27B when Triton and FlashAttention 2 are installed. **Auto** uses its recommended count, as it does for DFlash2 and DSpine.
- **DSpark** is also the prediction method of **Inkling 2 Mini**, which comes with its own DSpark drafter (a 0.6 GB file, downloaded with the model when Speculative Decoding is on, and about 1 GB of VRAM with its context cache). **Auto** loads it unless the GPU has 8 GB or less or the drafter would leave too little VRAM for the model. With **Number of Tokens** on **Auto**, each prediction takes 0 to 7 draft tokens, chosen from the speed measured on your GPU while Deepy writes: tool calls, code and lists get several, while long prose, especially deep into a long conversation, gets few or none and then runs at the speed of Disabled. A fixed 1–7 is also possible. The console reports at each unload the share of predictions that used drafts and the tokens per prediction.
- **DFlash2** supports 1–7 draft tokens on Qwen3.8 Q2, Q3 and Q4, and 1–5 on Bonsai PTQ1, when Triton and FlashAttention 2 are installed. WanGP selects the Qwen drafter for Q2/Q3/Q4 and the Bonsai-adapted drafter for PTQ1 automatically.
- **DFlash2** is also available on **Qwen4-35B-A3B** (both quantizations), with its own drafter (a 0.5 GB file, downloaded when you select it). It predicts up to 7 tokens per pass; with **Number of Tokens** on **Auto** it uses 3, its fastest count. It is faster than MTP on code and step-by-step reasoning, and slightly faster on conversational prose. Auto keeps MTP for this model.

Each method label includes its estimated additional VRAM: approximately 0.5–1 GiB for MTP and 4–5 GiB for DSpark or DFlash2 at roughly 32K context. Auto adds between zero and the MTP cost. Longer context, draft count, and model choice affect actual usage. Compare representative prompts before choosing a prediction method: Disabled can be fastest, especially with Bonsai.

This setting changes response speed, not the quality or speed of image, video, or audio generation.

### Prompt Enhancer usage and sampling

These controls affect the shared local language model's output style. They are normally best left at their defaults.

- **Prompt Enhancer Usage** chooses whether normal WanGP generations enhance prompts automatically or only when you click the enhancer button. The manual button is available in both modes when the enhancer is enabled. Automatic enhancement can add detail but can also reinterpret carefully written prompts. **Recommendation:** use **Manual Button Only** when prompt fidelity matters; use **Manual Button + Automatic on Generation** when you routinely start from short ideas.
- **Sampling Temperature** controls creativity. Lower values are more consistent and literal; higher values are more varied but more likely to wander. **Recommendation:** keep the default `0.6`; try `0.3-0.5` for precise instructions or `0.7-0.9` for ideation.
- **Sampling Top-p** controls how broad the model's word choices can be. Lower values narrow responses; higher values add variety. **Recommendation:** keep the default `0.9` and adjust temperature first.
- **Randomize Prompt Enhancer Seed** allows different wording and ideas on repeated requests. Disabling it improves repeatability when the prompt and settings are unchanged. **Recommendation:** keep it enabled for creative work; disable it when comparing configuration changes.

### Deepy

This chooses the assistant level:

- **Disabled** removes the conversational assistant while leaving ordinary WanGP generation available.
- **Deepy Zero** prioritizes speed and direct execution with the selected templates.
- **Deepy Prime** adds planning, model discovery, durable workspace files, and optional external services for multi-step work.

**Recommendation:** use Zero for isolated operations and Prime when the request requires multiple dependent steps, model comparison, project files, or external tools. See [Choose Deepy Zero or Deepy Prime](#choose-deepy-zero-or-deepy-prime) for engine requirements.

### Deepy VRAM Loading Mode

This controls how long a local Deepy model stays in GPU memory. It is not shown for a remote engine.

Local Prime can reuse a checkpoint of the system instructions and tools when a new chat starts. Each Plugin has its own checkpoint in RAM for up to ten minutes after a job ends. A different model, context size, prompt or tool list can require a fresh prefill. **Unload models and extensions** and Soulmancer's **Unload** free cached local checkpoints across apps and ordinary chat. Your saved messages stay intact.

- **Unload from VRAM as soon as possible** frees memory after Deepy becomes idle, but the next request must reload the model and starts more slowly. **Recommended for:** GPUs that need nearly all available VRAM for image or video generation; this is the safest default.
- **Unload if VRAM is requested by another WanGP component** keeps Deepy responsive between requests but gives its memory back when another operation needs it. **Recommended for:** most systems with enough VRAM to hold Deepy during normal browsing and light generation.
- **Always loaded in VRAM** gives the fastest Deepy response times. A generation still gets the memory it needs: it takes the parts of Deepy it requires, and Deepy's conversation memory only when nothing else is left (it is then saved to RAM, not lost). Deepy's next answer brings them back without starting the conversation over. **Recommended for:** systems where you alternate between Deepy and generations, or where Deepy asks for progress while a generation runs.

In every mode, quick tools that need little memory (image and video inspection, transcription, masks, vocal removal) keep Deepy loaded while they run and take from it only the memory they need, so Deepy continues right after them. With **Always loaded in VRAM**, a prompt enhancement runs beside Deepy's conversation instead of interrupting it.

These partial releases need the *MMGP Optimized VRAM Allocator* (the default, see [CLI.md](CLI.md#vram-allocator)); with PyTorch's allocator, Deepy is released whole as described above. If generations fail to fit after changing this setting, move one level toward earlier unloading.

### Context Window Tokens

The context window is how much recent conversation, tool output, and project state the local model can consider at once. A larger value helps Deepy follow long projects and retain more detail before summarization, but its KV cache consumes more VRAM and long context can take longer to prepare.

- **20K** is the minimum, suitable for short Zero conversations, and uses the least memory.
- **32K** is the practical minimum for Prime with **Summarize**.
- **48K or more** supports **Summarize with Thinking** and longer projects, with increasing memory cost.
- **Very large windows** are useful only when the extra history materially improves the workflow and the displayed KV-cache estimate fits comfortably alongside your generation models.

**Recommendation:** start around 20K for Zero, 32K for Prime, or 48K for Prime when using compaction thinking. Increase it only when Deepy summarizes too often or loses relevant recent detail.

### KV Cache Quantization

The KV cache holds the active conversation context in GPU memory. Quantizing it reduces that memory cost without changing the model checkpoint.

- **Auto** chooses for your installation: Q4 when the GGUF and Triton kernels are installed and the GPU is an RTX 30XX or newer, fast INT8 with the GGUF kernels alone, and BF16 otherwise. **Recommended for:** most users.
- **Disabled (BF16)** uses more VRAM and avoids cache quantization. **Recommended for:** quality-sensitive troubleshooting, or systems where INT8 cache performance is worse.
- **INT8** uses about half the KV-cache VRAM and makes larger context windows practical. **Recommended for:** long Prime sessions or tight VRAM, provided the installed kernels support it efficiently.
- **Below INT8** (INT8 keys with Q4 values, Q6, Q6 keys with Q4 values, Q4.1, Q4) shrinks the cache further, by a quarter to almost a half of the INT8 size. The first page of the conversation and the most recent tokens always stay in INT8; only the older middle of the context uses the smaller format. Q6 and INT8 keys with Q4 values are practically indistinguishable from INT8 on long texts; Q4.1 and Q4 cost a little precision on the oldest part of the context. Decoding speed is unchanged; reading a long prompt is 5 to 12 percent slower. **Recommended for:** very long Prime sessions on cards where the cache, not the model, is what no longer fits.

**Exact Sink and Recent Tokens** appears with a cache below INT8 and chooses which tokens keep the INT8 precision: the first page plus the last 1024 tokens (recommended), the first page plus the last 256 tokens, the last 1024 tokens alone, or none for a uniformly quantized cache.

With the recommended choice, when Deepy goes back more than about 1024 tokens to an earlier point of the conversation (when it summarizes a long turn, for example), the tokens just before that point are rebuilt from the smaller format, so Deepy can continue slightly differently from the first time. **First page + last 1024 tokens in INT8, also exact after rewinds** keeps an INT8 copy of them at each point Deepy can go back to: it then continues exactly as it did the first time, as with an INT8 cache. It costs about 20 to 45 MB of RAM for each such point and no VRAM. Answers are not measurably better: choose it when you compare runs or want reproducible results. Whatever the cache, a text read in one go and the same text read in several parts can still lead to slightly different answers: the model rounds its calculations differently.

The context-window label displays an estimated cache size. Treat that estimate as VRAM reserved before image or video model requirements.

### KV Caches Kept in RAM

This limit also counts conversations kept ready on external engines. Deepy keeps a connection or session handle in memory while the provider manages its own cache. See [Resuming saved sessions](REMOTE_LLMS.md#resuming-saved-sessions).

When you go back to a conversation you left (your chat after a Showrunner request, or a production you worked on last), Deepy continues from its saved cache instead of rebuilding its context, so it answers in seconds rather than up to a minute. Each conversation keeps one cache, restored when it next needs Deepy; the oldest makes way once the limit is reached, and that conversation simply rebuilds its context on its next request.

- **2** (default) keeps your chat and your last production ready.
- **More** keeps more productions ready, at the cost of RAM: 64K tokens of context take about 1.2 GB in Q4, 2.1 GB in INT8 and 4 GB in BF16.
- **Disabled** frees that RAM, and every conversation you come back to rebuilds its context. **Recommended for:** low RAM.

### Compaction Type When Context is Full

Compaction decides what happens when the live conversation no longer fits in the context window.

- **Discard Oldest Entries** simply removes the oldest context. It is fast but may lose goals, decisions, references, and unfinished plans. **Recommended for:** short, disposable Zero chats only.
- **Summarize** condenses older work while preserving important goals, decisions, completed actions, file references, and next steps. It requires at least 32K context. **Recommended for:** most long sessions and all local Prime use.
- **Summarize with Thinking** lets Deepy reason before creating the summary, improving preservation in complicated projects at the cost of more time and a minimum 48K context. **Recommended for:** long Prime workflows with many dependencies, not routine one-step requests.

Summaries help but cannot guarantee perfect recall. Keep critical specifications in your request (one longer than about a fifth of the context window is summarized too) or in a workspace document when mistakes would be costly.

### Faster Context Reading

Available with the local Qwen models when **KV Cache Quantization** is INT8 or below. Before it can answer, Deepy reads everything new in the conversation: your message, tool results, documents, or a whole conversation you come back to. When enabled, that reading is up to twice as fast, and the gain grows with the length of the conversation.

- **Disabled** reads with the most reproducible arithmetic and no extra memory. **Recommended for:** cards where graphics memory is tight during long conversations.
- **Enabled** favors speed. It takes up to about 140 MB of graphics memory while reading, whatever the length of the conversation, released afterwards. The wording of answers can differ from what the disabled setting gives; quality measured the same in our tests. **Recommended for:** long conversations and work with many tool results.

### Skip Low-Ranked Experts

Available with Qwen3.8 Flash-Next. When enabled, the model leaves out the least important part of its work when that part is not already in graphics memory. Answers come faster, about 15-30% on a 32 GB card in our tests, and slightly less precise.

- **Disabled** keeps full quality. **Recommended for:** careful work, where a precise answer matters more than speed.
- **Enabled** favors speed. **Recommended for:** long answers and exploration, where you would rather have the text sooner.

### Faster CPU Experts

Available with Qwen3.8 Flash-Next and Qwen4. On cards that cannot hold the whole model in graphics memory, the processor computes the part that does not fit. Disabled, it computes it exactly as the graphics card would, so an answer is the same whatever your card's size. When enabled, the processor takes a faster, slightly less precise route: answers come about 1.2 to 1.6 times faster on 8 to 12 GB cards with the IQ4_XS and IQ2_XS quantizations in our tests, and change little on 16 GB cards, where almost everything fits.

- **Disabled** keeps answers reproducible: the same question with the same settings gives the same text. **Recommended for:** 16 GB cards and above, and comparing results.
- **Enabled** favors speed; the wording of an answer can change from one run to the next. **Recommended for:** 12 GB cards and below.

A first installation of WanGP enables it on cards of 12 GB or less.

### Repetition Penalty

When enabled, this reduces rambling and repeated phrases across Deepy's responses and planning. It costs roughly 10% of local text-generation speed.

- **Enabled** produces cleaner long responses and plans. **Recommended for:** normal use, especially Prime.
- **Disabled** is slightly faster but can become repetitive. **Recommended for:** maximum-speed experiments or troubleshooting only.

### Filesystem access

Under **Configuration > Deepy / Prompt Enhancer > Deepy Capabilities**, Prime groups its options into **Filesystem**, **Guidance**, **Skills**, **Memory**, **MCP Servers**, **Python**, **Internet Access**, and **Transcription** tabs. Deepy Zero shows only **Filesystem**. The **Internet Access** tab contains Web Search, the Civitai API key, the Hugging Face token, and their OS Credential Manager options. The **Transcription** tab chooses the transcription model (Whisper only, or a Nemotron model for Advanced Transcription) and, for Nemotron, your names and jargon.

Filesystem access determines which local files Deepy can inspect or create. Use the smallest scope that supports the task.

For Zero:

- **Disabled** prevents filesystem tools. **Recommended for:** generation-only use.
- **Read Outputs + Selected Folders** lets Deepy inspect existing files without changing them. **Recommended for:** analysis, lookup, and media-selection workflows.
- **Read / Write Outputs + Selected Folders** allows file creation and changes in the configured locations. **Recommended for:** tasks that explicitly require file editing or organization.

For Prime, its session workspace always remains available for drafts and project files. The outside-workspace choices are:

- **Outputs only (read)** keeps external access narrow. **Recommended for:** most users and projects that can keep working files in the session workspace.
- **Read outputs + selected folders** adds read-only access to chosen source folders. **Recommended for:** projects that consume an existing media or document library.
- **Read + create in outputs; read/write selected folders** allows new output files and full work in selected folders. Existing files under WanGP output folders remain protected from overwrite, rename, move, and deletion. **Recommended for:** only projects that need Deepy to maintain files outside its workspace.

### Additional Filesystem Folders

Add one folder per line to make specific project locations available. An optional alias gives Deepy a short, unambiguous name for the folder:

```text
"D:\My Media" media
E:\Projects\Current project
```

**Impact:** broader folders expose more filenames and content and, with write access, allow more changes. **Recommendation:** add the narrowest project folder possible instead of a drive root, give it a clear alias, and remove it when the project is finished.

### Read Everywhere

This allows Deepy to read absolute paths anywhere the WanGP process can access. It does not expand write access.

**Impact:** convenient references to arbitrary local files become possible, but Deepy can also read unrelated or sensitive files if asked. **Recommendation:** leave it disabled and use selected folders. Enable it temporarily only when read-only work genuinely spans many locations.

### Deepy Prime Guidance

The **Guidance** tab's **Deepy Prime User Guidance** field provides standing instructions applied to future interactions. Use it for durable project preferences such as quality priorities, approval points, naming conventions, or how to choose models.

**Impact:** broad or conflicting instructions affect every request and can make otherwise simple tasks less predictable. **Recommendation:** keep guidance short, specific, and reusable. Put one-off requirements in the request itself. Do not paste secrets into this field, especially with a remote engine.

### Skills

The **Skills** tab creates, lists, edits, imports and archives your skills: see [Your own skills](#your-own-skills-prime).

**Impact:** each skill's description is added to every Prime session (a few dozen tokens each, shown under the list), and Prime follows a skill's instructions whenever a request matches its description. **Recommendation:** keep descriptions short and specific, put standing preferences that apply to every request in Guidance instead, delete skills you no longer use, and read a skill from elsewhere before importing it.

### Memory

The **Memory** tab turns **Enable Shared Memory** on or off (off by default) and lists, edits and deletes the notes Prime keeps across sessions: see [Memory](#memory-prime). Each session's own notes are always on.

**Impact:** with shared memory on, the first line of each shared note is added to every Prime session (shown under the list), and Prime acts on what the notes say. **Recommendation:** turn it on when you want Prime to remember your preferences between sessions, and review the notes from time to time: delete the ones that are no longer true.

### External MCP Servers

External MCP servers give Prime access to additional applications, data, or specialized tools.

**Impact:** they can make cross-application workflows possible, but may send prompts or files to another process or service and may perform actions under that service's permissions. A broken server can also delay or prevent its tools from being used. **Recommendation:** configure only trusted services needed for a real workflow, review their permissions and privacy terms, and remove unused entries.

### Allow Searching for Changed MCP Executable Paths

Some locally installed MCP programs place each version in a different folder. When this option is enabled and the saved executable disappears, Deepy may look in sibling version folders for the newest executable with the same filename.

**Impact:** local integrations survive routine upgrades more easily, but WanGP may run a newer version than the one originally configured. **Recommendation:** leave it disabled for tightly controlled environments; enable it for trusted local tools that update frequently and whose version-folder layout is stable.

Use Prime's session workspace for plans, drafts, and other files that belong to a long project. It offers the safest default place for durable working material and remains useful after older conversation content is summarized.

## Example requests

Focused requests for Zero or Prime:

```text
Generate a cinematic image of a robot violinist on a rainy Paris rooftop at night.
```

```text
Edit the selected image so the background becomes a neon alley while keeping the character identity. Use 8 inference steps.
```

```text
Transcribe audio track 2 from the selected video with word timestamps.
```

```text
Use the selected portrait and the last audio clip to make a talking video.
```

Multi-step requests suited to Prime:

```text
Generate a master image of a robot dancing beside a horse in a nightclub. Create a second image with the same subjects and setting but a different pose. Check identity and composition, revise if needed, then generate a transition between the two images.
```

```text
Create a portrait for an introduction video, generate a short speech explaining WanGP's capabilities, then combine the portrait and speech into a talking video.
```

## Performance diagnostics

In the Deepy web app open **Settings → Performance Diagnostics**. These local Deepy Prime tests also run inside Soulmancer diagnostics with the engine selected for Soulmancer.

- **Quick Diagnosis** uses a temporary session and a fixed prompt. It measures the first and warm passes, separates prefill setup from prompt processing, then pauses for a simulated tool, reacquires the GPU, restores the context and decodes again. It runs no generated tools.
- **Full Diagnosis** also tests a longer prompt, repeats the short prompt and compares warm decoding with speculation disabled if the selected engine uses it. It compares resuming straight into generation with reading 64 new tokens first, as happens after a tool returns a result. Both tests end with the same prompt. Results depend on the prompt. A high acceptance rate alone does not establish a speedup.
- **Diagnose Next Reply** traces an actual local turn. Send a message after arming it. The exclusive times count each interval once. The timeline shows nested calls and should not be added up. The storage check can include restoring model weights. A long storage check alone does not establish graph recapture.

Compare **First output ms** with **Remaining tokens/s** to see whether a slow start accounts for a low average. The first output can contain several tokens with speculative decoding. For mixture-of-experts models, **GPU experts %** shows the percentage of experts with a copy in VRAM at each stage. The live test reports this for the first action of the reply.

Check **Deepy model** before comparing machines. The **Deepy** section lists both the selected settings and the values loaded for that run. **Loaded speculation** identifies native MTP, a separate drafter such as DFlash2, or disabled. Draft counts are limits and individual passes can use fewer tokens. **Loaded weights**, **Loaded KV cache**, context, thinking, compaction, CUDA graphs, memory policy and model-specific options are included. A separate **Without speculation** test leaves the main configuration intact.

Bonsai 2.5 is a dense model and has no expert placement phase. Its smaller checkpoint leaves more room for the operating system to keep weights in RAM. On a mixture-of-experts model, weights can return to VRAM during the first prompt processing or decode after the context has been restored.

In the isolated tests, **System disk reads MiB** covers model acquisition. **Suffix system disk reads MiB** and **Decode system disk reads MiB** cover the new prompt tokens and generation separately. A value near zero during a reload suggests the weights were already in memory. These counters include other programs and appear only when available. **Process reads MiB** can include data served from memory.

Run isolated tests when idle. They can load checkpoints and release models, but leave your saved settings and chat intact. Cancel stops an isolated test at a safe boundary. Cancelling a live trace leaves the reply running.

Choose **Download Report (.txt)** for a file you can attach to a support request. **Copy Report** and **Download JSON** are also available. Reports include the configuration and measurements without prompts, replies, media or paths. Save the report before starting the next test. No report is sent automatically.

## Practical tips

- State the final goal, the source media to reuse, and any details that must not change.
- Give an exact resolution such as **1920×1080** when size matters. Prime filters models by pixel budget and can suggest an available tiled two-phase mode. Missing or ambiguous limits use a shared 1080p budget (1920×1088 to include aligned presets). Deepy rejects generation requests above the active maximum or below the minimum; the global UI 3K/4K+ option does not bypass this check. Input fitting or block alignment may still affect final dimensions. The Presets / MP switch does not change an agent's requested size.
- Use Zero for a direct task and Prime for planning, model comparison, validation, or a chain of dependent actions.
- Ask Deepy which template, defaults, or LoRAs are active when you want to confirm the setup.
- Put recurring model-specific choices in a linked template instead of repeating them in every prompt.
- Specify a time, frame, or audio track when the source contains several possible references.
- Ask for word timestamps when segment timestamps are not precise enough.
- Use **Pause** to temporarily suspend work without abandoning the turn.
- Use saved sessions and copied gallery media when a project must remain portable after source files move.
- You can ask Deepy WanGP-specific questions instead of searching the manuals yourself.

---

> Applies to: Choosing, enabling, launching, configuring, and using Deepy Zero or Deepy Prime in Gradio, CLI, and the standalone Web app, including media, templates, scheduled jobs, publications, Plugin workflows, sessions, workspaces, phone access, voice input, and network protection.
