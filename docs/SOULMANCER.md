# Soulmancer

Talk face to face with an animated character. You speak or type; the character answers aloud, its face and body animated live as it
speaks. Deepy Prime is its mind, ZONOS3 Mini its voice and Vidu S3 Avatar its face, all running on your own GPU.

Open **Soulmancer** from the app bar or visit `/soulmancer/` for full screen. Choose **Avatar** to talk with your cast or **Studio** to perform lines and direct a production.

If you used the Avatar app, your conversations, productions, cast and settings carry over automatically. On first launch, WanGP renames the `avatar` folder under your settings directory to `soulmancer`. Old bookmarks still work.

## Starting a Conversation

1. Use the tabs above the portraits on the start screen. Choose **Solo** for one character or **Group** for up to three. In Group, pick the characters in seating order.
2. Turn on **Audio Only** to talk by voice alone, or leave it off to see the characters move (see **Audio Only** below).
   Live video keeps each speaker in close-up, including during actions.
   Click **Start Conversation**. Soulmancer remembers the last Solo or Group session you launched and keeps a separate cast for each tab. For scripted lines, see **Studio** below.
   The first start of a WanGP session loads the voice, the transcriber, Deepy and the avatar model, which
   takes a minute or two; the character then greets you and introduces itself.
3. Press and hold **Hold to Talk** or the **Space** key while you speak and release it when you are done, or type a message and
   press **Enter**. You can cut in at any time. The browser stops the voice and discards unplayed video and queued lines,
   including other speakers. The conversation and replays keep the part that played.
4. **Pause** beside **Hold to Talk** freezes playback. **Resume** continues from the same point. Sending a message while paused cuts in instead.
   The current line can finish rendering in the background. The next line waits for Resume.
5. **End Session** returns to the start screen. It stops playback and releases the session's video history.
   The models stay loaded for reuse. Starting another conversation still warms up the new character's video.
6. **Unload** beside **End Session** ends the conversation and releases the Vidu transformer, refiner and text encoder.
   You can also use **Unload** on the start screen after ending a session. The voice, speech recognition and Deepy stay available. Unload also frees cached local Deepy checkpoints for all apps and ordinary chat. Saved conversations remain available. Use **End Session** to keep the current prompt checkpoint warm for another session.

Click **Avatar** in the toolbar to return to the Solo and Group picker. During a live conversation, **Switch Cast** opens the selected cast's latest conversation. **Cancel** or **Escape** keeps the current session running. Use **Manage Avatars** below the portraits to create, import or edit avatars.

Soulmancer remembers the last mode you selected in this browser. A running session takes precedence.
Reopening Studio leaves the stage idle until you choose a production.

The toolbar shows the current activity alongside the mode buttons. A thin bar shows progress when a task
reports it. A moving bar means the task is still running without an estimate. Switching modes during a live
session asks you to confirm before ending it.

In live Avatar conversations, Deepy reads the media generation guide when it needs to create or edit media.
Speech and stage controls are always available. Avatar conversations skip the shared Plugin toolbox.
Studio keeps its own tools for preparing a production.

To follow model requests, tool calls, replies and any thoughts the model shares, enable **Settings → General → Show Deepy chat tab**.
Select **Deepy** in the right pane to read the conversation. Return to **Conversation** or **Timeline** to
speak or direct. Studio keeps one conversation from the initial brief through design, revisions, dialogue
and direction. Expand **Soulmancer: Prepare** to see the story, casting instructions or requested edits.
Each generated audition and portrait from that action has its own tool card with a playable or viewable
result. **Soulmancer: Say** shows the dialogue and cues sent to the stage. **Soulmancer: Listen** ends an exchange.
You can reopen the conversation even if the tab was off during setup. Older recordings with separate
writing steps keep their step menu. The tab is off by default. Manual takes do not start a writing job.

In Deepy Prime's **History**, choose **Soulmancer · Avatar** or **Soulmancer · Studio** to review saved Deepy sessions. Conversations with the same cast share a gallery. **Session Media** shows the items used in one conversation and **Entire Workspace** shows the cast's gallery. **Open in Soulmancer** opens the conversation or production without starting a performance. A running Soulmancer session takes precedence.

Each new production gets its own gallery workspace, including productions started from a template. The workspace takes
the production's title when the draft is ready and follows title changes through approval. A number distinguishes
productions with the same title. Review, playback
and Ultra rendering use that same workspace. You can also open **Media Generator → Ask Deepy** on the
left. The same chat stays visible between writing requests, including during director review and playback.
Its title starts as **Studio** and uses the production title once available. You can browse
other workspaces without moving the production's media. If you send Deepy your own request between exchanges,
your conversation returns. The next writing request brings the production back into view.

The toolbar shows live model speed and response time. Hover over the response time or focus it with
the keyboard to inspect the breakdown and copy it. An automatic exchange reports time to the first
video chunk. A reply to a direction also includes the wait until you see it.

### Audio Only

Turn on **Audio Only** to talk with Deepy by voice alone, with one character or a group. A glowing ring takes the place
of each character's picture: its bars show the frequencies of the voice as you hear it. You can choose each character's
color in the avatar editor. Everything else works as usual: the microphone modes, typing, interruptions, replays and exports.

Choose it when you want the quickest answers, when your GPU has little VRAM to spare, or when you simply want to talk while you do something else.

- The switch is on the start screen, and in the top corner of the stage while you talk. Changing it during a conversation cuts the current answer
  and continues the same conversation the other way. Going back to video loads the avatar model again, which takes longer.
  Your choice is remembered for the next conversations.
- The avatar model is not loaded, and not downloaded if you never had it. If it was still in memory from an earlier conversation, it is released.
- Deepy, the voice and the speech recognition stay in VRAM together. When one of them needs more room, the others give back
  only what is missing and take it again later. With enough VRAM nothing moves between your words and the answer.
  This needs WanGP's own VRAM allocator, the default on NVIDIA GPUs. With another allocator the models take turns, as they do with video.
- The characters no longer act: outfits, backgrounds, gestures and pictures they hold up are not shown. You can still ask Deepy to make
  separate images, videos or recordings. Clothes and backgrounds chosen earlier with video come back when you turn Audio Only off.
- An exported conversation shows the character's portrait while an audio-only line plays.

**Studio** always uses video.

### Choosing When the Microphone Listens

Use the menu beside **Hold to Talk** to switch modes for the current session.
Choose **Mic settings…** in that menu to set the **Default Recording Mode** for conversations you start in this
browser. You can also adjust the pause before sending and how much speech it takes to interrupt.

The background of **Hold to Talk** fills as the microphone picks up sound, including room noise. In automatic modes,
**Hearing you…** means the browser has detected speech and started a message. If the background stays empty while
you speak, check that your browser is using the right microphone and that it is unmuted.

- **Manual** is the default. Starting a conversation leaves the microphone off. Hold the button until the page says
  **Release to send**. A headset may need a second to wake up. Speak once the background responds. A tap shorter than 350 ms of recording leaves the reply playing. If the browser asks for
  permission after you let go, allow it and press again when you are ready.
- **Auto Listen** waits for the characters to finish playing on this page and for Deepy to be listening.
  Speak when you see **Listening…**. A pause of about two thirds of a second sends the message.
  If you hear other people in the room, try **Settings > Microphone > Background Voice Filter > Strong**.
- **Auto + Interrupt** keeps listening once the session is ready, including while Deepy reloads or prepares a reply.
  When your message is transcribed, Deepy can stop thinking and answer your updated request.
  If you speak over a character or a reply arrives while you speak,
  playback pauses immediately when speech is detected. With **Idle Animation** on, the character can keep
  moving while the microphone checks what you said. Your final words replace the rest of the reply.
  If the microphone picked up a noise and no words are recognized, playback continues where it paused
  without a warning.
  Use headphones if sound from the speakers triggers an interruption. Echo cancellation depends on your
  browser and equipment. With a quiet microphone, send one message before you try to interrupt.

If you say more before hearing a reply, Soulmancer gives Deepy all the parts together, in order.
The recordings stay separate in the conversation. While you wait for that reply, automatic listening
ignores a standalone “mmm” or “mm-hmm” so a background sound cannot replace your question.
A standalone “yeah” detected automatically while that answer is pending appears under **Insert unsent words**.
You can still answer a character with “yeah” or “mm-hmm” once the reply starts, or use **Hold to Talk** to send it deliberately.

The button background follows the microphone level. **Hearing you…** means the browser has detected speech.
Your words appear in the conversation while you speak. In video mode, they can briefly lag behind while the GPU
finishes a video step. The last words look paler because they can still change as you go on.
In either automatic mode, you can press **Send** with an empty message box to finish a visible voice message immediately.
Live transcription helps replies start sooner because the message is already read when you stop talking. It needs
an NVIDIA or AMD GPU and the **NVIDIA Unified ASR** voice model, which WanGP uses by default for the 25 languages it covers (see
[Microphone](#microphone)). With Whisper, the text appears once the message is sent.

Automatic modes keep the microphone open while the session is active and the page is visible. The browser checks
for speech locally and sends nothing until it finds a voice. If you start quietly, it keeps up to three seconds
of the opening on this page while it checks for speech (one second with **Strong** after it learns your volume).
**Auto + Interrupt** keeps that opening even if the
character finishes speaking mid-word. If you cancel a recording, WanGP discards what it received. Each automatic message lasts
up to 30 seconds. Other voices in the room can trigger a message. **Manual** lets you decide exactly what to send.
**Pause** releases the microphone and saves unsent speech. If you already typed something, the draft stays untouched.
Choose **Insert unsent words** to add the transcript. A single word from automatic listening also waits there for review.
Otherwise the transcript goes in the empty message box. If the recording is uploading, the words arrive when it finishes.
**Resume** leaves the draft in place. Review it and press **Send** when ready.
Hiding the page releases the microphone and discards any unfinished recording.
Ending the session closes the microphone. Opening a page on an already running session leaves it in **Manual**.

### Following the Reply

**Answered in** measures from sending a message, sharing a file or finishing a voice message until your browser draws the first
speaking frame of the reply. **First chunk** ends earlier, when the server publishes the first video chunk containing speech.
The gap includes delivery, decoding and playback buffering. Hover over the timing to see the server's breakdown.

The console shows two different rates. **Generating Speech** counts ZONOS audio frames. **Avatar video generation
between chunks** measures the server's video output during a line, including time spent waiting for speech.
ZONOS can still be making the rest of the line while Vidu animates the first words. The two models take turns
on the GPU. New movement directions also take time to process. The video rate appears after at least four
updates and excludes the wait for the first picture. Playback runs at 24 fps.

The avatar can render ahead of playback. Once the requested lines have been generated, Deepy can return to listening
or work on the next task while you still hear the reply. In a group the voices play in order, and the silence timer
starts when the last voice finishes.

Soulmancer numbers lines internally across all speakers, even when Deepy queues several replies. When you interrupt,
Deepy gets the last completed line, the words you likely heard from the current speaker and the range to discard.
If your words are still being transcribed, Deepy waits for them before answering again.
It uses voice alignment when available, then estimates from playback time and line duration or speaking rate.
With **Idle Animation** on, the player looks for a recent quiet moment in the same view. When no quiet frames match,
the character can still hold a pose until the next reply.

When the camera stays at the same distance, the next video for an interrupted character starts with the last displayed frame available in the recording.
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
- **Replay a request** with the round arrow at the upper right of your message. After you confirm, Soulmancer
  keeps that request, removes the later messages and their generated media, and answers it again. The new
  response may differ. Spoken requests reuse their transcript and recording. New uploads stay attached.
- **Rewind** lets you replace a request. Hover over your message and click the double arrow at its lower right.
  Confirm to remove that request and everything after it from the conversation. The cast waits for your new input.
  Soulmancer restores the earlier table, each character's last recorded frame and, for new conversations, their saved
  clothes, setting and props. Local Deepy uses the nearest matching checkpoint in RAM for the current conversation.
  With an external engine, Deepy starts a fresh provider conversation and sends the retained history once.
  After a restart or a conversation switch, Soulmancer can resume from recent dialogue. Rewind leaves shared memory notes alone.
  Soulmancer removes unchanged generated files it can trace to the discarded turns. Uploads, files still referenced
  by another conversation, previously downloaded exports and older untracked media are kept.
- Click the **film icon** above the conversation or **Export This Conversation** at its end. Choose a layout and
  any subtitles in **Export Conversation**, then click **Export Video**. The browser remembers your last confirmed
  choices. **Cancel** or **Escape** closes the window without starting an export.
  The video skips pauses while the characters think. A strip shows progress, then **Play** and **Download**.
  You can close the page while the server makes the video. It uses the format in **Configuration → Outputs**,
  including the GPU's hardware encoder when enabled.
  - Export plays each microphone recording in full, matching its volume to the conversation. For typed messages, it uses your voice
    if the conversation contains at least three seconds of recorded speech. Otherwise it uses your **About You** voice.
  - **Cast and chat** shows the characters on the left and each message on the right as you hear it.
    In a group, an outline marks the speaker.
  - **Cast only** centers the characters and hides the chat, names and speaker outlines.
  - The video's metadata keeps what made it: WanGP's version, the characters' profiles, your name, and the settings of the
    conversation's sessions (avatar weights, text encoder, video quality, Deepy's model).
  - You can export during a session too, the conversation so far included; its voice then speaks your typed requests between the
    characters' lines. Conversations whose lines were not recorded (before replays existed) cannot be exported.

### Subtitles and Audio

- Select **Create a separate subtitle file (SRT)** with either layout. When the video is ready, click **SRT** to save
  the captions. Timing within each spoken line is approximate. Lip-sync recordings need a transcript for captions.
- Open **Download individual lines (WAV)** in the export window and click a recorded line to save its audio
  at 48 kHz. Interrupted lines end at the cut. You can do this without starting a video export.
  To keep direct links in chat, turn on **Show WAV shortcuts in chat** in the same section. This takes effect immediately.

## Studio

Choose **Studio** in the toolbar. Both starting points lead to the same stage, timeline and export tools.

- **Free Stage** starts with your own avatars. Pick up to eight in order. The first three appear on stage.
  You can name the production, choose **Preview quality**, set card transitions or add reference images.
  Click **Start**. The cast waits for your lines. There is no story setup or automatic writing.
- **Create a Production** starts with a story brief and a cast review. After approval, the actors perform the story
  with automatic dialogue on. See **Creating a Production** below.

**Let Deepy continue automatically** controls who writes the next exchange. Turn it off to finish the current
exchange and wait for your input. You can still ask the **Director** for an exchange or a specific number of
rounds. Select an actor to perform your own lines. **Continue** asks for the next exchange. Turn automatic
dialogue back on to let the cast continue from what has happened on stage. Use **Pause** to queue several
lines or directions before resuming.

The selector starts on **New production**. Choose **Reset** to clear the current setup, including any
prefilled story, cast and stage images, and restore the default settings. Saved productions and drafts are unchanged.

Under **Saved productions**, select a recording or draft and choose **Resume** to return to the stage or a draft review. A resumed recording
waits for your direction. **View & export** lets you inspect the timeline without starting the models.
Earlier Role Playing sessions and Theater projects appear here too.

## Performing Your Own Lines

Select a speaker, then choose **Say Exactly**, **Script** or **Lip Sync**. These controls are available
in both Free Stage and a planned production.

- **Type** uses the selected character's voice. Try `[whisper] Did you hear that? [pause 1s] [excited] There it is!`
  Brackets are reserved for voice cues. Pronunciation and emphasis depend on the voice.
- **Script** accepts up to 32 lines and 4,000 characters in total. Start each line with a cast member's name and a colon.
  Give each character a distinct name. For example, with Gizmo and Zoe in the cast, enter these two lines.

      Gizmo: Are you ready?
      Zoe: [happy] Let's go!

- **Lip Sync** starts with a microphone recording or uploaded audio. Use **Record**, then **Stop Recording** and
  listen before sending, or **Choose Audio** to upload a file. Use 0.25 to 60 seconds of audio, up to 32 MB.
  Choose the character under **Speaker** and the delivery under **Voice**.
    - **Keep Original Voice** is the default. The soundtrack keeps the recorded voice and its expression. You can
      supply a transcript for captions. Soulmancer skips transcription and voice generation.
    - **Use Avatar Voice** lets the character perform the line. Choose **Prepare Script** to run Whisper, which knows when each word is said, and see
      the words with suggested ZONOS cues. Correct any transcription errors and adjust or delete the cues before
      choosing **Perform**. For example, try `[calm] I can't believe it. [pause 0.8s] [excited] We won!`
      ZONOS uses the character's own voice. The face follows the newly generated speech.

To use **Prepare Script**, turn off automatic dialogue and wait for the current exchange to finish.

**Prepare Script** estimates pace, pauses, emphasis and changes in loudness and pitch. The suggestions approximate
your delivery. Emotional intent and precise timing can differ. Use a clear recording of one English speaker.
Preparing a script uses the GPU for transcription only when requested. It adds nothing to the conversation until
you click **Perform**. A retake of the new voice opens the editable script under **Type**.

An optional **Facial direction** such as *Smiles and looks to the left* applies to the whole take. Click **Perform**.
Use **Retake** on a completed take to replace it in place. The other lines keep their recordings.

## Creating a Production

Choose **Studio** → **Create a Production**. Give Deepy a premise, a tone and any important plot points. Set a target
of 30 seconds to 5 minutes of dialogue and choose one to eight actors. Pick existing avatars or leave any slots,
including all of them, on **Deepy creates**. Give each role an optional name and short description. For example,
cast Jack as Odin and describe him as a weary ruler with a dry wit. A blank name keeps an existing avatar’s
name or lets Deepy name a new character from the description and story. Your saved avatars stay unchanged.

**Dialogue style** defaults to **Natural** for everyday speech. Choose **Cinematic** for terse exchanges,
**Theatrical** for heightened reactions, **Literary** for more lyrical language or **Custom** to describe
your own style. The brief sets the language. Each speaker can change delivery within a scene.

Add up to six images and label each as a prop, scenery or a costume.
**Background variation** and **Costume variation** each range from **None** to **Very high**. None disables
optional changes. Story events and director requests can still change the look. The number of
changes depends on the length of the production and what happens in each exchange.

The setup starts with your last request. Adjust the cast, sliders and reference images for this production.
The following settings apply to this production.

- **Card transitions** controls entrances and exits. **Cinematic** slides the cards into position.
  **Manga** adds a quick zoom, tilt and speed lines. An image or video takes a place beside up to two
  actors, then returns that place when it finishes. **Off** uses straight cuts and full-screen media.
  The live stage also respects your device's reduced motion preference. **Cast and chat** exports use
  a simpler version of the selected motion. **Cast only** keeps straight cuts and full-screen media.
- **Preview quality** uses **Maximum Speed** for this production. The actors render at half size without refinement or upscaling.
  The browser enlarges the resulting quarter-size video. Other sessions keep your usual settings. You can render the final performance in Ultra later.
- **Let Deepy add cutaways** allows Deepy to insert images, videos or music at a specific point between lines.
  Ask for one in the brief or as Director. Try “Open on a still of the flooded harbor for six seconds, then
  let the captain speak.” The action pauses while the insert plays on stage. Images hold for five seconds
  by default, or two to twenty seconds as directed. The production and its export include the same inserts.
  Generating them can take time. Leave this option off for uninterrupted dialogue.

1. Select **Write story**. Deepy plans the events and ending, then prepares the cast before review. WanGP
   makes the new voices together using your default **Speech from Description** template, then makes the
   portraits together with your default **Image Generator**. The first use may download models.
2. Review the story and chapters, using one line per chapter. Select each character’s tab under **Cast**
   to check their portrait, listen to their voice and edit their details. A dot marks a missing preview.
   Existing avatars keep their usual voice and portrait unless you replace them for this production.
   **Audition text** gives each character a short speech in their own style. It stays out of the performance.
   To hear your own wording, edit it, remove the voice and choose **Fill gaps with Deepy**.
3. Type in **Feedback for Deepy** at the bottom as you scroll through the preview. Choose **Float** to drag
   the box beside the preview, **Dock** to put it back, or **Collapse** to make room without losing your notes.
   You can request changes to existing assets as well as the story. For example, “Give the
   captain a deeper voice and make the ending hopeful.” Choose **Update with Deepy** and review the result.
   Deepy is instructed to leave everything else as approved. To hear a new take with the same direction,
   ask Deepy to regenerate a character’s voice or remove that voice and fill the gap.
4. Under **Suggested props**, check the objects you want, add optional comments and choose **Generate selected
   props**. Suggestions cost no image generation until selected. If there are no suggestions, use **Suggest props**.
   Review the results under **Stage references**. Use the trash can to remove an image, or select the prop
   again to regenerate it. You can also add your own images. The six-image limit includes uploaded references.
5. Use **Upload** on a cast card to supply a portrait or a voice sample with at least three seconds of speech.
   Or use the trash can beside a portrait or voice, add optional comments and choose **Fill gaps with Deepy**.
6. Choose **Start production** once all requests are applied and every role has a portrait and voice. Deepy writes the lines during
   the performance. ZONOS3 uses the approved samples for the dialogue. Deepy keeps your original brief,
   the full approved outline and the dialogue already heard in view while it writes. Actors can exchange
   several lines in one turn. Deepy can queue neighboring short chapters together to reduce pauses.
   After an interruption, only the part that reached you counts as performed.

During review, **Save draft** saves your edits and closes the review. You can leave fields empty or
save with missing portraits and voices. To continue, open **Studio** → **Saved productions**, select the
entry marked **Draft** and choose **Resume**. This returns to step 2 in the same workspace with your
previews, stage images, selections and feedback. Deepy only generates replacements when you ask.
Saving again updates that draft. Cancelling leaves the last save intact. **Start production** turns the draft
into a performance.

With **Prepare continuity notes** enabled (the default), Deepy plans private acting notes, the events that set up later scenes, the timing of
revelations and essential changes of scenery. This adds one writing step before the cast starts. Studio saves
these notes with the production and reuses them on resume. Dialogue is improvised as the story unfolds.
Each discovery or promise that Deepy marks belongs to its line. Rewinding, replacing or cutting off that line
removes the mark. The surviving dialogue and your directions take precedence over the plan.

Under **Saved productions**, **Use as template** copies a saved performance’s setup and reference images. Keep the
premise, cast size and role descriptions to reuse the outline and compatible portraits and voices.
You can rename a role in setup and keep the outline. Changing a role description requests a new
story. The new production has its own transcript and recordings. **Open performance** lets you edit the original.
**Delete** asks for confirmation before removing that performance and its files.

Deepy chooses up to three actors to appear from left to right. When a new speaker needs a place on a full stage,
the actor who spoke least recently steps out. The cards switch when the next line plays, even if the
renderer is already working on a later speaker. Once the current batch finishes rendering,
Deepy can write one exchange ahead while you watch, including across chapters. The cast and scenery stay in
place until playback catches up. Giving a direction discards the unused draft and resumes from what you heard.
Actors settle into the scene during their silent warmup. When time allows, an incoming actor can warm up
while the previous lines play. Offstage actors keep their video history in RAM so they can return without
restarting. Large casts use more RAM. A first entrance, a new setting or an interrupted take can still
take time. The duration is a target for speech.

Choose **Director** to steer the scene. The request appears in chat and stays out of the spoken performance.
Choose an actor's button to speak for them, even from offstage. Type and press **Enter** or use **Hold to Talk**.
The button shows when your input is being processed. Recordings are transcribed and delivered in the actor's
own voice. Your lines carry a **You** badge. Deepy uses the same voice cues as in ordinary Avatar conversations.
You can also type a cue yourself, for example *[whisper] Hide the key. [loud] Come in!*

While the production runs, sending a direction cuts the current line and discards unplayed dialogue. Press **Pause**
to queue several directions and character lines. You can switch roles between entries. The queue stays
visible until you press **Resume**. The cast performs your lines in order and, with automatic dialogue enabled, Deepy continues from what
the audience heard, using your directions together.

Ask for a specific number of rounds, for example “Two more rounds. The captain changes sides and helps
the prisoners escape.” Each round is one exchange and can include several speakers. You can also ask for
more rounds at curtain call. A requested change of setting or clothes takes priority over automatic variation.
For example, “Take us above the clouds and put the captain in a red cloak.” Changes appear as the actors speak.

Hover over a completed line or focus its buttons with the keyboard. On touchscreens the four corner buttons
stay visible. These controls also work in **Studio** → **Saved productions**.

- **Replay** at the top right plays the recorded line.
- **Retake** at the top left lets you type or record a replacement. Review and correct the transcription
  before confirming. It keeps later lines and uses the original actor, stage
  positions, background, costume and props. The video is generated again, so details may vary. Older productions
  without per-line history use the last saved appearance.
- **Delete** at the bottom left removes only that dialogue after confirmation. Later recordings stay in place.
- **Insert** is the plus button between dialogues. It adds a line or media after the selected line. Choose a speaker
  and type or record their words, or choose **Direct a line** and describe what you want them to say.
  You can also request an image, video or music using your default templates, even if automatic cutaways
  are off. These inserts appear in the transcript and export. Later lines keep their recordings.
- Hover over a director request and choose **Edit direction**. **Save note** corrects its wording and keeps
  the recording. **Replay from here** replaces the direction and, after confirmation, removes the following
  performance so the cast can play a new continuation.
- **Rewind** at the bottom right removes the selected line or direction and everything after it, following confirmation.
  Give a new direction, speak as an actor, or choose **Continue** to resume the production from that point.
  If several lines were written together, Soulmancer restores the earlier prompt and supplies just the lines that survived.
  For a line interrupted during playback, Soulmancer estimates which words reached you from the audio timing.

You can also replay individual lines or export a video from a previous performance.
Characters created in Studio stay with their production and do not appear in the regular avatar picker.

For a production recorded with **Preview quality**, open **Export** when the stage is waiting or at curtain call or from a saved performance. **Use preview footage** exports
the recording immediately. **Re-render in Ultra** ends the live session and generates fresh actor video
at 720p with full refinement and 2× upscaling before composing the export. It uses the original portraits,
recorded speech, timing, directions, references and seeds. Expressions and motion can vary. Video cutaways
made at preview size are generated again at the original template size. Still images and music are reused.
Allow time and disk space for rendering. The original performance remains available.

## Showing Things to the Characters

Ask for an action and the character can perform it while speaking. Try “Balance an apple on your head” or “Make a dove fly out
of your hat.” You can ask for a different setting or outfit, then continue the scene in the next reply. Short, clear actions work
best. Fine movements and the exact positions of objects can vary.

For a longer movement in live video chat, try “Dance for me” or “Turn around on your chair for four seconds without talking.”
You can ask for a sequence too. Try “Say ‘Here goes!’ and sway from side to side for three seconds, then roll your shoulders
for three seconds.” To control when the character speaks, try “Bow, then say ‘Hello’ when you’re upright again,”
“Say ‘Hello’ while waving,” or “Say ‘Here goes!’ first, then bow in silence.” Each character in a group can do this
in the same reply. Deepy can direct up to six consecutive movements per line, timed in half-second steps.
Each movement lasts 0.5 to 5 seconds and the sequence can last up to 15 seconds. When speech ends first, the first fully silent half-second
switches to a closed-lips direction for the remaining movement. You can interrupt it just like speech.
The camera stays close. For a dance, ask for shoulder rolls, swaying or hand movements.
When the start and end poses look alike, Deepy can describe intermediate poses so the movement is visible.
If the character skips part of a movement, try describing the pose halfway through it.
Use extra phases for distinct steps such as raising a hand, waving and lowering it. Dividing a turn into
more phases can make the character pause or reverse direction. A face can look different as it comes back into view.

For an object, say where it starts and where it should end up. Try “Silently lift a red mug, take a sip and lower it
out of view. Spend two seconds on each step.” You can ask the character to keep an object for the next reply.
Playing an instrument this way is a visual performance. It does not generate instrumental audio.

Vidu can create an outfit, prop or setting directly while the character speaks. Each character keeps their clothes and setting
through conversation and actions unless you request a change or the story calls for one. Mentioning Paris in conversation
leaves the scene in place. Ask to change just the jacket to keep the current background, or ask to return to the original
outfit and setting to start again from the selected portrait. Small visual details can drift during large movements.
A specific item, such as a jacket you designed, can use your photo or
a custom image made for that purpose. A portrait that shows the shoulders and upper chest gives clothes more room
than a face filling the frame. For a jacket or shirt, describe visible details such as the collar, shoulders and sleeves.
It uses a garment photo as a clothing reference for the speaker. If a change misses, describe what you can see.
Deepy is prompted to retry the live direction and avoid claiming success from the spoken line alone.

In a live chat, the **paperclip** can share [text, PDF and Office documents](DEEPY.md#attach-documents-in-deepy-prime) with the characters. Type a question first, then choose the file to send them together. The original stays with that conversation, including when you replay the request.

The paperclip button also shares an image, a video or a sound with the characters. They can look at it or comment on it. An image
can also supply something inside the scene. Try “Open this box”, “Let this kitten climb onto your shoulder”, “Wear this jacket”
or “Move to this beach”. For a literal picture, ask the character to hold up the photo. A character can use up to three
reference images at once.

## What the Characters Make for You

Try “Everybody, choose a costume and go to the Moon.” Then ask “Make a video of the three of you exploring the Moon.”
For the live scene, each character can change directly in their own window. Deepy can describe a shared background once
and Soulmancer includes it in each speaker’s direction. In a close-up, describe what you want to see behind the characters.
Soulmancer keeps each speaker’s outfit, setting and persistent objects separately. Try “Gizmo, keep a gold compass
clipped to your chest.” Move everyone to a different location and Gizmo keeps the compass. Ask to put the compass
away or return to the original outfit or background to reset that part of the scene.

While online, Soulmancer can download the models for its cast picture and video templates, Studio previews and cutaways
even when Deepy's [Allow Model Downloads](DEEPY.md#allow-model-downloads) is set to **No Downloads**.
Offline, these features require the model files to be installed already.

For a video featuring the cast, Deepy is instructed to check your default video template with references first,
including on Replay, unless you name a model or template. Once the model is selected, Deepy aims for 15 seconds
within its limits. A duration you specify takes precedence.
Ask for a short conversation or specify exactly what each character should say.
Deepy is instructed to script the words or keep the characters silent with ambient sound. With MiniMax H3 Ref2VA,
it can pair up to three voices with their corresponding pictures. The samples guide newly spoken words.
A separate shot for each speaker can help. The model can still mix up voices, add words or miss lip sync.

Each selected custom voice contributes a named WAV excerpt of up to five seconds to the cast gallery. This leaves
the full voice sample used for live speech unchanged. For a preset voice, Soulmancer takes the excerpt from the first
suitable recorded line of at least two seconds. Deepy can also use those voices for separate speech requests.

For the separate video or group picture,
Deepy is instructed to call `soulmancer_photos` and pass one current image per requested character to a generator that accepts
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

Click **Play** on an app to open the Apps gallery player inside Soulmancer. You can move, pause, minimize, expand or download the app.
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
  The description can have up to 8,000 characters, counted under the field. Say how the character speaks as well as who they are:
  dialect, slang, bluntness and favourite expressions are followed as written, and a few example lines help. Long descriptions
  use part of Deepy's context, so for a group of detailed characters choose a larger **Context Window Tokens** in Deepy's settings.
- **Speaking style** sets this character's conversational tone. Leave it on **Character default** to follow the personality.
- **Reply length** guides casual replies. **Standard** is the original target of one to three short sentences
  under 50 words. **Brief** asks for one short sentence. **Natural** asks for one to three sentences without
  a word target. **Detailed** asks for three or four sentences with specifics and can take longer. Explicit requests for a length,
  story, explanation or exact wording take priority. You can give each speaker a different length.
- **Expressiveness** guides the voice cues and gestures Deepy writes for this character. Choose **Restrained**,
  **Expressive** or **Theatrical**, or leave **Character default** to follow the personality. Each member of a group
  can have a different setting. Changes apply when you start or resume a conversation. **Say Exactly** still follows
  your own directions.
- **Color in Audio Only**: the color of the ring shown for this character's voice in Audio Only conversations. Pick one of the
  ready-made sets or any color of your own; the ring adapts it to the light and dark themes. With **Auto**, the characters of a group get different colors.
- **Look** (optional): a short description of the portrait, used in group conversations so the characters know what the others look like.
- **Voice**: one of the built-in voices (click a voice to hear it, click it again to stop it), or a voice of your own: **Use a Voice Sample** takes an audio file
  of one person speaking clearly, without music, 10 to 30 seconds being best (the first 60 seconds are used). The character then speaks
  with that voice, chosen with **Your Sample**; **Replace** or **Remove** it at any time. Use only a voice you have the right to use.
  Every character speaks at the same level, whatever its voice, including a voice copied from a sample; its emotions (a whisper,
  an exclamation) still make it a little quieter or louder.
  Open **Record or check a voice sample** below the voice picker to record a sample or check one you uploaded.
  **Check Sample** estimates audible duration, level, possible clipping and background noise in the browser.
  Listen to the sample before saving the character.
- **Portrait** lets you pick a built-in portrait or upload your own. A head-and-shoulders picture facing the camera works best.
  **Solo** keeps the whole photo and adjusts the video shape to fit it. Soulmancer extends the edge pixels to fill any gaps.
  This is most visible on photos taller than 1:2 or wider than 2:1. **Groups** share one frame size, so the edges can be
  cropped. For a group, use photos with similar proportions and leave room above the head and beside the shoulders.
- Live conversations use the main portrait. If you saved a second view in an earlier version, Soulmancer keeps that image
  and your framing preference with the character. Editing its name, voice or personality leaves both intact.
  Replacing the main portrait unpairs the old full-body upload.

Editing a built-in character saves a copy and keeps the original. If the character is in the selected group,
the copy takes its place in the same seat when you click **Done**. The original cast keeps its conversation history.
Use different names for the characters in a group so Deepy can address each one.

**Export** (in a character's form) saves the character as last saved, including the portrait, optional full-body image, framing, voice sample, personality, speaking style, expressiveness, reply length and look, in a
.zip file. **Import Avatar** (in the Cast window) adds a character from such a file, as a new character of yours: a way to keep your
characters, move them to another PC or share them.

## About You

**About You** (the person icon at the top) tells the characters who you are: **Your Name**, how they call you, and **About You**, a few
words they know about you (what you do, what you like). Both apply from the next session. **Your Voice** speaks the requests you typed
in an exported conversation. Choose **Male Voice** (Cillian, Irish English), **Female Voice** (Imogen, British English) or a sample of
your own (10 to 30 seconds of clear speech without music). Click a voice to hear it and click again to stop.

The export uses punctuation to guide the delivery of typed messages. You can direct a message yourself by typing a cue such as
`[whisper] Is anyone there? [excited] We found it!` or adding a pause with `[pause 1s]`. These cues stay visible in the chat.
Export uses your cues in place of automatic delivery for that message. Re-export a conversation to hear a new voice.

## Settings

The gear icon opens **Settings**. Switch tabs to review your choices, then select **Done** to save all tabs or **Cancel** to discard changes.

### General

- **Idle Animation** keeps the character moving while you talk. When the video runs far enough ahead of speech,
  the character occasionally refreshes its listening pose with a blink, a small nod or a head tilt. Otherwise it can
  reuse a listening clip. When you interrupt, Soulmancer looks for a recent quiet moment that matches the
  character on screen. If the outfit or setting has changed and no matching clip is available yet, the picture
  holds until fresh video arrives. Turn this off to hold the last picture whenever the character stops speaking.
- **When You Speak While Deepy Works**: what your words do while Deepy is making something it announced (an image, a video).
  **Let It Finish** (the default) lets it finish, then Deepy answers you. **Cancel the Work** cancels it at once and Deepy answers you
  without waiting: quicker when you change your mind, but a remark while you wait cancels it too.
- **Memory**: what the characters remember between conversations. Each conversation always keeps its own notes, so a resumed
  conversation goes on where it was. **Off** keeps it at that. **Avatars' Memory** lets every character and conversation share notes
  about you (your name, tastes, plans, what was talked about), kept apart from your main Deepy's notes; they are listed below the
  choice, where you can read them, forget one, or forget everything. **My Deepy Memory** uses your Deepy notes instead, shared with
  Deepy and the other apps (Configuration > Deepy > Memory, where shared memory must be on). A change applies from Deepy's next
  request.

### Microphone

- **Default Recording Mode** starts out as **Manual**. Choose **Auto Listen** or **Auto + Interrupt** to open
  the microphone when a conversation you start in this browser is ready. Changing this preference leaves the
  current session alone. Switch its mode beside **Hold to Talk**.
- **Background Voice Filter** applies to both automatic modes. **Automatic** learns your speaking volume from
  the first message it understands in each new conversation and adjusts with each new message. Pausing or
  changing microphone modes keeps the current calibration. It ignores quieter voices when deciding
  whether to start a message or interrupt playback. In a room with other people talking, try **Strong**.
  It also limits the opening to one second and lets a message end while quieter voices continue.
  It can miss soft speech. Choose **Off** to pick up more distant speech. The filter uses volume, so two people
  speaking equally loudly into the microphone can both trigger it. Send a message with **Hold to Talk** to
  recalibrate after moving closer or farther away. Your filter choice stays in this browser.
- The model that turns your voice into text is WanGP's **Live Voice Model**, in **Configuration > Extensions > Speech Recognition**.
  **Auto**, the default, uses **NVIDIA Unified ASR** for the 25 European languages it covers: it gives the quickest answers
  and shows your words while you speak. Speakers of other languages get Whisper. If your browser is set to another language
  than the one you speak, choose the model yourself (see
  [Voice input and transcription](DEEPY.md#voice-input-and-transcription)). The change applies to the next session.
- **Voice Delivery Cues** is on by default. After three usable voice messages, Soulmancer can tell Deepy if you sound
  noticeably faster, slower, louder, quieter, higher or lower in pitch than usual. The comparison uses recent messages
  in this session. Deepy gets a short description, including when you use a remote agent. Turn it off to skip the analysis.
- With **NVIDIA Unified ASR**, transcription starts as you speak. It normally updates after 400 ms of new audio,
  including the lead-in, and can take longer on a busy GPU. After 160 ms of quiet in automatic mode
  (400 ms with **Strong** once calibrated), Soulmancer
  requests an early reading so your message can be ready when the pause ends.
  If a reading comes back empty, the last words stay visible. Soulmancer can send them if it confirms that
  only a short pause followed. If the final words are uncertain, check the text box for an editable draft.
  For a single uncertain word in automatic mode, or if you already typed something, look below the box.
  Choose **Insert unsent words** to add the preview to your draft or **×** to dismiss it. Neither sends a message.
- **Pause Before Sending** controls when an automatic message goes to Deepy. **Quick** waits 440 ms and **Patient** waits one second.
  **Adaptive** starts at 480 ms for short messages and allows more time when you pause mid-sentence.
  Return to **Standard** for the usual 660 ms. If you resume before the pause expires, Soulmancer keeps the whole
  message and starts the quiet timer again. Brief, faint sounds can extend the pause by up to 240 ms while
  the microphone checks whether you have more to say. Once sent, the message is final. Wait for the microphone to listen
  again or use **Auto + Interrupt** to cut in during a reply. For longer pauses, use **Hold to Talk**.
- **Speculative Replies** is on by default. In either automatic mode, local Deepy can start drafting from the
  words already transcribed during a pause. The microphone still waits for **Pause Before Sending**.
  If you continue speaking, Deepy discards the draft, rewinds to the checkpoint before those words and
  listens for the rest. It can reuse a draft only if the final transcript and instructions match exactly.
  When there is time and GPU memory left, Soulmancer also prepares the first spoken line privately.
  With an idle video avatar and enough room, Vidu can also prepare inputs. It starts the first
  denoising pass early only when Deepy and Vidu can share VRAM. A change of shot, outfit or scene
  can skip this step. Playback, recording and tool
  calls wait for confirmation. If you resume speaking, Soulmancer drops the private audio and video
  work. Incomplete lines and changes to the text, speaker or voice use normal speech synthesis.
  This takes extra GPU work during pauses. It requires live transcription and an available local context with room
  to draft. Typed messages, **Hold to Talk** and interruptions during playback use the usual path.
  Hover over **Answered in** to see the time spent drafting, preparing speech and video, and
  rewinding the checkpoint. **Waiting to rewind** shows how long an operation already underway
  took to stop. Video blocks count completed transformer blocks in the first pass.
  Work during a pause overlaps listening and counts separately from the reply time.
- **Interrupt Deepy’s Thinking** applies to **Auto + Interrupt**. **Immediately** asks Deepy to stop as soon
  as your final transcript is ready. You can give the current thought up to 250 ms, 500 ms, 1, 2 or 5 seconds
  to finish. Deepy uses the new message sooner if the thought ends early. Partial words, silence and cancelled
  recordings leave the thought alone. This setting stays in your browser. **When You Speak While Deepy Works**
  separately controls whether to cancel an image or video generation.
- With **Auto + Interrupt**, you can temporarily lower playback when a sound might be speech. It returns to full
  volume if the sound stops. **Speech Needed to Interrupt** defaults to **Standard**, which takes at least
  220 ms of voiced sound during playback. It can also recognize separate syllables with 360 ms of speech in
  the last 700 ms, a change in volume and a strong ending. Choose **Allow short gaps** for an additional
  check that can respond sooner. It looks for 320 ms of voiced sound in the last
  400 ms, with a sustained ending and a change in volume. This can pick up background sounds sooner.
  **Ignore brief sounds** requires more sustained speech. This can let a quick “mm-hm” pass and can also miss
  a short command like “stop.” This setting only applies while a character is speaking.
- **Escape** can discard a recording before it is sent. In **Auto + Interrupt**, the paused reply continues.

### Performance

- **Shorten casual replies when video generation falls behind** is off by default. When enabled, Soulmancer checks
  the time taken to generate recent speech video. If generation consistently falls behind playback, Deepy aims
  for under 25 words per speaker, or about 12 on slower runs. This reduces the amount of video to generate.
  It applies only to **Standard** reply length. Requested lengths and scripted lines still take priority.
- **Show first audio and silence detection times** adds details under **Answered in**. **Send to first audio**
  measures when playback starts, even if the first samples are silent. With automatic listening you also see the
  quiet time before sending. **Speech end to audible reply** estimates the full wait from your last detected sound
  to the first audible part of the reply, including both the quiet time and any leading silence in the generated audio.
  It uses the browser's audio clock and cannot measure speaker volume or room acoustics.
  Use **Performance Diagnostics → Diagnose Next Reply** for
  suggestions based on measured video and playback times. It leaves your settings unchanged.
- **Video Quality**: the size of the video. 480p answers fastest; 540p and 720p look sharper but may not keep up with real time on
  every GPU, so the character can lag behind its own voice.
- **Rendering** groups presets by whether the refiner runs. The percentage is the generation size relative to **Video Quality**. The multiplier is applied to the decoded frames. Skipping the refiner halves their width and height before upscaling.
  - **Auto** chooses a preset based on the GPU, the selected size and whether the memory profile and preload settings are expected to stream weights.
    - At **480p and 540p**, Auto uses **Quality** on an RTX 5090 or equivalent when it expects the full model to fit. Otherwise it uses **Fast** with at least 20 GiB of VRAM or **Very Fast** below that.
    - At **720p**, Auto uses **Fast** on the RTX 5090 tier and **Very Fast** on other GPUs.
  - **With Refiner** preserves fine detail such as hair and clothing. **Quality** renders at the selected size. **Ultra** doubles both dimensions for large displays and Studio exports. It can sharpen fine edges but it costs more time and bandwidth. For facial likeness, start with **Quality**.
  - **Without Refiner** saves memory and avoids transferring refiner weights. **Fast** keeps the full generation size for facial likeness and restores the selected dimensions with ×2 upscaling. **Very Fast** uses ×2 upscaling to deliver about 67% of the selected dimensions. **Maximum Speed** skips upscaling for Studio previews and leaves the browser to enlarge a quarter-size video.
  - The percentages apply to both width and height. Exact dimensions depend on the portrait and model rounding.
  - Older settings move up to the nearest retained preset. **Balanced +** and **Balanced** become **Quality**. Both former **Faster** choices and **Very Fast (50% ×2)** become **Very Fast (67% ×2)**. Existing recordings stay unchanged.
  - All modes keep the text encoder, free-form directions and image references.
- **Upscaler** chooses how Rendering enlarges frames. **Quality** and **Maximum Speed** skip this step.
  - **Auto** shows the method it will use. It prefers **DLSS** when available and falls back to **FSRCNN**.
  - **DLSS** uses NVIDIA DLSS 5 Neural Rendering. It requires a compatible installation.
  - Soulmancer uses a fixed DLSS intensity of **0.25** at ×2 to keep fine details stable on faces and clothes.
  - **Reduce DLSS Shimmer** reduces repeating two- and four-pixel patterns before DLSS enlarges them, then smooths small differences between consecutive frames in nearly still areas. It is on by default for Soulmancer. Turn it off to compare the original output or save CPU time. The filter keeps one previous frame at each size and never waits for a future frame.
  - **FSRCNN** runs a small neural network on each frame. It downloads about 19 KB on first use and works without DLSS. It can sharpen edges but cannot recover all the detail lost when you skip refinement.
- Soulmancer starts the first video chunk as soon as the voice supplies enough speech. After that, Vidu can
  share weight transfers across up to four half-second chunks of speech already available. MMGP decides
  separately for audio and video as the amount of each model in VRAM changes. This works with every memory profile.
- **Deepy Engine** applies when you start or reopen an Avatar conversation. It leaves WanGP's saved settings alone.
  - **Auto** uses **Qwen3.8 Bonsai 2.5** on computers with up to 64 GiB of RAM and your configured engine above that.
    For Bonsai it enables MTP speculative decoding from 10 GiB of VRAM. Below that it turns speculation off.
  - **Use Current Deepy Engine** follows WanGP Configuration, including a remote engine.
  - **Qwen3.8 Bonsai 2.5 with MTP (64 / 10 GB)** predicts several tokens at once. This can speed up replies at the cost of extra VRAM.
  - **Qwen3.8 Bonsai 2.5 without MTP (64 / 8 GB)** frees more VRAM for Soulmancer by disabling speculation, even on a larger card.
  - The numbers suggest a system RAM range (up to 64 GiB) and a GPU size (10 or 8 GiB). Both choices also work on machines with more RAM.
    Both run the local 27B PTQ1_0 model with 32,000 context tokens. Context summaries run without thinking because thinking during
    compaction requires at least 48,000 tokens. The first use may download model files.
  - When Soulmancer selects Bonsai, including through **Auto**, both keys and values use Q4.
    Deepy's Q4 or Q4.1 choice and any configured exact-token window are preserved. Other formats switch to Q4 for the conversation.
    **Use Current Deepy Engine** keeps your usual Deepy settings. **Video KV Cache** only affects the video model.
    For example, Deepy's Q4_1 with one INT8 prefix page and 1,024 recent INT8 tokens takes about 668 MiB at 32,000 tokens.
    The full context is allocated by default. Below 10 GiB of VRAM with VMM and CUDA graphs, Bonsai without speculation
    reads long prompts in smaller batches to reduce temporary memory. The desktop and other applications also need VRAM.
  - A request from the main Deepy chat or another app such as Showrunner returns Deepy to its usual engine.
    Soulmancer keeps its own conversation and resumes it on your next message. Changing engines takes time to reload the weights.
- **Keep Bonsai in Reserved RAM** appears in **Settings > Performance** when you select Bonsai with or without MTP.
  **Follow Deepy Settings** is the default. **Enabled** pins about 5.5 GiB of Bonsai weights in system RAM so Deepy can
  return to VRAM faster after the avatar speaks. **Disabled** leaves those weights unpinned. The choice applies when
  you start or reopen a conversation. **Auto** and **Use Current Deepy Engine** always follow Deepy's own setting.
  - Soulmancer recommends enabling this when the video avatar and Bonsai are unlikely to stay in VRAM together
    and the Reserved RAM budget has room. Pinning offers little benefit when both stay in VRAM.
  - The automatic memory profile and text encoder choices account for the extra RAM. If the combined models
    exceed the budget, Soulmancer suggests disabling pinning here. Your other Deepy sessions keep their own settings.
- **ZONOS Voice Weights** defaults to **Auto (Q4)**. Both Auto and **Q4 + Q4 Residual** follow WanGP's
  **Q4 Transformer Preference** within the available voice formats. The voice supports NVFP4 and W4A8.
  When W4A4 is requested, the voice falls back to NVFP4 on Blackwell or W4A8 on earlier GPUs.
  Older manual 4-bit settings now use Q4. Choose **Original (BF16)** to keep the original voice weights.
  Soulmancer downloads the selected weights on first use. Both 4-bit formats compress the routed experts and include a second
  4-bit approximation of their rounding error. They save about 630 and 614 MiB of weights respectively in RAM and
  when the voice is loaded in VRAM. Timing and pronunciation can change. Start or reopen a conversation to switch.
  For the selected Q4 voice, Soulmancer looks first for a local **Pruned** checkpoint, then **Compact**, then the standard file.
  Compact saves another 174 MiB by storing identical empty rows once. Pruned saves about 180 MiB in total by also storing
  the order for processing these rows. Both use the same weights and can skip groups of empty rows on supported Triton GPUs.
  The first-use download still provides the standard Q4 file when neither local version is installed.
  With CUDA graphs, Soulmancer also asks MMGP to keep the streaming audio decoder in Reserved RAM after the voice model.
  This uses up to 355 MiB more of the existing budget and can shorten the wait when the voice resumes.
  Other models can reclaim that space while the voice is idle.
- **Video KV Cache** controls how Soulmancer stores keys and values for previous frames. The dropdown shows the precision
  **Auto** will use. New configurations start on Auto. Saved manual choices stay selected.
  - Auto selects **Q4** below 12 GiB of VRAM, or with up to 32 GiB of RAM when Soulmancer expects to stream weights.
    It selects **16-bit** from 28 GiB of VRAM when the full model is expected to stay in VRAM. Otherwise it selects **INT8**.
  - **16-bit** keeps the original values. **INT8** uses about 53% of that space. **Q4** uses about 28%, including scales,
    and can change motion and fine details. Smaller caches also reduce transfers when the cache streams from RAM.
    These percentages apply to the video cache alone.
- **KV Cache While Waiting for Speech** controls the audio, caption and image reference KV caches and temporary buffers.
  **Video KV Cache** is independent.
  - **Auto** moves audio history, captions and image references to RAM at full precision and releases temporary buffers
    on profiles 4 and 5 or below 12 GiB of VRAM. On other configurations it keeps them in VRAM.
  - **Keep in VRAM** resumes the same speaker fastest.
  - **Release Temporary Buffers Only** frees working space without copying any of the three caches. With the MMGP VMM
    allocator, the same shapes can reuse the existing CUDA graphs.
  - **Move to RAM (16-bit, Exact)** also saves the three caches in RAM. **INT8** and **Q4** free the same VRAM
    with about 47% and 72% less RAM and transfer traffic respectively. Both can change the next animation after a
    pause. Auto always preserves full precision for these caches.
  - For a typical 480p session at half resolution, the caption buffer takes 192 MiB and audio history takes 87 MiB.
    Temporary buffers and image references depend on resolution. A session with no reference images has no image cache to transfer.
  - These settings take effect when the model actually waits for speech. An avatar still generating idle motion is active.
    In a group, speakers share the active buffers. When they switch, the outgoing speaker's audio history goes to RAM
    and any caption or reference without a saved copy is encoded again when that speaker returns.
- **Avatar Weights** controls model precision and the number of transformer passes.
  **Auto** selects three passes on RTX 5090-class GPUs (at least 170 streaming multiprocessors and 28 GiB of VRAM).
  Other GPUs use Q4 PDD with two passes after the opening chunk. Both Q4 schedules follow
  [WanGP's Q4 Transformer Preference](SETTINGS.md#choosing-q4-transformer-weights).
  Changing the format reloads the avatar at its next line.
  - **INT8 · 3 Passes** uses an 8-bit backbone and refiner (about 24 GB).
  - **Q4 · 3 Passes** uses a 4-bit transformer and full refiner (about 13 GB).
  - **Q4 PDD · 2 Passes** uses the standard transformer, a PDD adapter and a smaller refiner (about 10 GB total).
    The opening chunk uses three passes, then each chunk uses two. The W4A4 slim refiner keeps 12 trained down
    projections in W4A8. WanGP downloads the adapter and required refiner on first use.
    Saved Slim and PDD choices open as Q4 PDD.

  All Avatar weight choices use **DBM LightVAE** by default. This decoder was trained against the full Wan 2.2 VAE
  to reduce the fine grid pattern and retain more detail.
- **Text Encoder**: the model that reads the avatar's directions. **Auto** (the default) picks **8-bit** (about 10 GB) when your
  Reserved RAM holds it beside the avatar and Deepy, and **4-bit** (about 6.5 GB, a faster load) otherwise; 4-bit reads directions
  slightly less exactly, with no visible difference in tests. Changing it loads the avatar again at its next line.
- During a live session, Deepy's media generation tools and any jobs you start in the main queue use **Profile 0**. The queue returns to its usual profile when the session ends. The avatar uses its own setting below.
- **Avatar Memory Profile** shows the profile **Auto** would choose, how it loads video layers and the estimated Reserved RAM needed to include the text encoder.
  - With WanGP’s default video preload setting, Auto streams video layers at **7 GiB of VRAM or less** in every rendering mode. Up to **8 GiB**, it also streams when the refiner is on (**Quality** and **Ultra**). This leaves more space for the voice and video cache. An 8 GiB card running **Very Fast** still uses dynamic preload.
  - When the full plan fits in Reserved RAM, Auto includes the text encoder and chooses **Profile 2** for streaming or **Profile 1** for dynamic preload. Otherwise it leaves the text encoder in ordinary RAM and chooses **Profile 4** for streaming or **Profile 3** for dynamic preload.
  - With PDD, a 4-bit text encoder, a 4-bit voice and no Deepy reservation, the estimated threshold is **19.4 GiB** with the refiner or **16.9 GiB** without it. The estimate includes the audio models and cache space. The 8-bit text encoder adds about 3.6 GiB. Reserving RAM for local Deepy also increases the threshold.
  - With the MMGP VRAM allocator, **Profiles 1 and 3** preload as many blocks as fit. As the workload changes, MMGP accounts for other resident models, caches and working memory. Soulmancer normally keeps ZONOS on the GPU during a batch of lines. After the last line, it parks the voice so the next reply can reuse it if space permits. Vidu can reclaim that memory for video, then give back preloaded blocks when speech resumes. Without the MMGP allocator, Soulmancer suspends the voice instead.
  - At **6 GiB of VRAM or less** with **Quality** or **Ultra**, ZONOS finishes each line and makes its VRAM available before Vidu decodes the video. This can delay the first frame of longer lines. For faster playback on these cards, use **Very Fast**.
  - For local video conversations with the MMGP VRAM allocator and **Profile 0, 1, 3 or 3+** (including a matching Auto selection), Soulmancer measures how much VRAM Deepy releases for the greeting. If the warmed avatar leaves enough room for Deepy and working memory, both stay on the GPU between replies, even with full refinement. MMGP can reclaim parked blocks as needed. When space runs short, the models take turns using VRAM and Soulmancer checks again after conditions improve.
  - Vidu streams the text encoder when a new direction needs it. On **Profile 1**, the layers stream directly from Reserved RAM when the encoder fits in the reservation. Encoding releases its own buffers and leaves the video stages in place. A repeated direction can use the cached result.
  - Manual profile choices stay in effect. An explicit video preload setting in WanGP keeps the previous Auto selection of **Profile 1** or **3**. With default preload, **Profiles 2 and 4** stream the backbone and any refiner layers from RAM at each rendering size. Small base weights stay in VRAM. Lowering the resolution saves computation but the same weights still have to move.

## Group Conversations

In a group, up to three characters share the screen. They answer you, and they talk with each other too: when you stay silent for a
while, they carry the conversation on. The speaking character is outlined and the others keep listening until their turn.

“Everybody”, “every body”, “everyone” and “all of you” address the whole cast, including the last speaker. You can also
name a subset or exclude someone. Try “Everybody, move to a beach at sunset.” Each character has a separate video, so Deepy
is asked to give each of them a line with its own scene direction in the same reply. An outfit or scene change refreshes
that character’s listening animation after the line.

In both Solo and Group, Deepy gets a titled **original portrait** for each character in the cast’s gallery. As soon as
the server finishes recording a line, it saves the last frame of the clip as that character’s **current appearance**.
If you interrupt, the browser reports the last frame you saw. Soulmancer restores that frame for the interrupted character
and rolls back any queued changes for speakers whose lines never played. The original stays available for identity.
Deepy can inspect these photos when needed. A resumed conversation can recover its own saved outfit or background from its
recording, even if another conversation used the same cast in the meantime.

The first time a character speaks in a session, its video takes a few seconds to start; after that, the characters take turns in
about a second, each going on where it was.

## How Fast It Answers

Soulmancer learns the speaking pace of each preset and each cloned voice separately. If video consistently falls behind
speech, Deepy is asked to keep casual answers shorter. You can still ask for a detailed answer, a story or exact wording.

In **Studio**, the line number beside **first video** follows the dialogue you hear. Hover there for the timing breakdown.
The live frame rate and buffer estimate can show a higher line number because Studio renders upcoming dialogue during playback.
Hover over those figures for the latest Deepy token statistics. Preparing an actor for a first entrance can still exhaust the buffer.

At the start of an automatic production, **Buffering dialogue** can appear if rendering a half-second of video takes
at least 0.4 seconds. The browser allows up to six seconds from the first picture for one following line or twelve for two.
It starts sooner if those pictures arrive. This extra wait applies only at the opening. Between exchanges Studio can keep
rendering until eight or more lines are in the browser queue. Pause, director edits and cutaways still control playback.

Hover over **Answered in** for hearing, thinking, directions and setup, voice and face times. You can move the pointer
into the breakdown to read it or scroll. **Thinking** runs from the end of hearing until Deepy hands the reply to Soulmancer.
For local Deepy, **Thinking breakdown** shows elapsed time and token counts for prompt processing, reasoning, response text
and tool calls. The spoken lines and actions usually arrive in a tool call. **Setup, waits and handoff** covers the remaining
time, including model loading and waits for the GPU. These rows divide the Thinking time already shown above.

**Directions and avatar setup** includes planning, waiting for the GPU, encoding directions, preparing the speaker and handing off to the voice model.
On Windows, **Process reads** includes data supplied by the file cache. **System disk reads** measures physical reads across all programs during text encoding.
Compare several replies when other programs are quiet. If process reads are high and disk reads stay near zero, the cache is serving the requests.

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

Open **Soulmancer → Settings → Performance → Performance Diagnostics**. Use **Download Report (.txt)** to attach a readable file to a support request or Discord message. **Copy Report** copies the same text. **Download JSON** saves the measurements for comparison. Nothing is sent automatically.

- **Diagnose Next Reply** measures the next message you send in an active session. Close Settings, send the message and let the first speaker finish. Open **View diagnostics** to see how long it took to start playback and where the time went. For a group this covers the first speaking line. Closing the finished report dismisses its badge. You can reopen the report from **Performance Diagnostics**.
- **Quick Diagnosis** runs separate tests with the saved settings. End the session first and let any export finish. The tests use a temporary Deepy context, preset voice, built-in portrait and fixed audio for video. This separates voice speed from video production. A new stream includes portrait setup, so its first picture usually costs more than a reply in a running conversation.
- **Full Diagnosis** also varies context length, tests speculation off when available, compares automatic batching with single reads, runs 15 seconds of video, compares the enabled upscaler with no upscaling at the same generation size and changes the portrait. The same audio and seed are used for each paired video test. One comparison can be noisy. Repeat it before changing settings.

The findings can suggest a faster **Rendering** choice, a **Deepy Engine** comparison or a check of browser delivery
and buffering. These suggestions leave your settings unchanged. Repeat a similar reply before deciding what to change.

The report includes the Soulmancer **Deepy engine setting** and the [Deepy model and runtime settings](DEEPY.md) used for that test. For example, a conversation can use Bonsai 2.5 with MTP even when the main Deepy chat uses Qwen4 with DFlash2. Inspect **Loaded speculation** and **Loaded KV cache** when comparing two Auto configurations.

Compare **Decoded pixels before upscaling** when testing rendering modes. Maximum Speed reduces the backbone size and skips the refiner. With the VMM allocator, **Allocator recoveries during video** counts only recoveries during that particular video test. The process counter includes earlier work.

The isolated tests can load checkpoints and release tested models afterward. They do not change saved settings or add to the conversation. The first run may include disk reads, compilation and graph capture. The checkpoint read test leaves the file cache alone. A fast read with little system disk activity may have come from RAM.

Each chunk represents 500 ms of speech. **Average gap** measures publication speed after the first picture. **Minimum server buffer** is the worst cumulative lateness compared with publishing a chunk every 500 ms. The report shows which chunk set that minimum. For example, chunk 30 is due 14.5 seconds after the first. If it arrives at 27.4 seconds, playback needs at least 12.9 seconds of buffering. A fast average can still require buffering when several chunks arrive together. **Tightest margin** includes browser decoding. A negative margin means at least one frame missed its deadline.

For stuttering, keep the page in front and let the first speaker finish without pausing. Wait for **Browser playback (ms)** before downloading. **Tightest arrival margin** measures when the browser received each JPEG against its original playback deadline. If this stays positive while **Tightest margin** goes negative, check the JPEG queue wait, decode time, draw gaps and **Audio clock lag**. The player decodes up to one second ahead, so a stalled audio clock can also hold up decoding. **Playback overrun** measures how much longer the first to last frame took to display than their timestamps predict, including any pauses.

If the report says **Partial browser playback**, it is still worth sharing. **Browser frames** shows how many pictures arrived, decoded and appeared on screen. **Browser audio packets** shows how many pieces of speech were waiting to play. Some timings need both the opening and closing pictures. Interrupting early or closing the page can leave the report with only server timings.

If playback deteriorates over time, save one live report while it is smooth and another when it stutters. Compare **Before reply** with **Before reply** after similar pauses between turns. **After reply** captures a different stage, when the server finishes publishing the first speaking line. Locked RAM can already be counted in process memory.

The Deepy tests show the wait for the first output separately from the speed of the remaining tokens. Full Diagnosis also measures the cost of reading new input after resuming. In a live conversation, Deepy can do this while the last part of the speech plays. Use **Diagnose Next Reply** to check how much of that work is still needed when you speak.

For a reproducible issue, share both the live report and the isolated report. Save each before starting another test. The server keeps only the latest report for each app in memory. Reports include hardware, software versions, model settings and measurements. They omit messages, generated text, media, names of characters and local file paths.

## Getting the Best Speed from Your PC

Soulmancer’s settings start on **Auto**: they read your GPU, VRAM and RAM and pick for you. These tips explain the choices and what to change when replies feel slow.

1. **GPU speed sets the pace, VRAM sets what fits.** Even an RTX 5090 can need several seconds of buffering at native 720p. Set **Rendering** and **Upscaler** to **Auto** to reduce this delay. On Windows and WSL, you can [install DLSS 5](DLSS5.md). Where only DLSS Frame Generation is available, Auto uses FSRCNN for spatial upscaling.
2. **Check the response breakdown.** Face measures the first video chunk. Delivery and playback wait includes the time spent buffering enough video for smooth playback.
3. **With 64 GiB of RAM or less, leave Deepy Engine on Auto.** Soulmancer selects Bonsai 2.5 for its conversations. You can also select it explicitly to free memory on a larger PC.
4. **To use a cloud agent**, choose **Codex**, **Claude Code** or **OpenCode** under **Configuration > Deepy / Prompt Enhancer**, then **Use Current Deepy Engine** in Soulmancer. Answers count against your subscription.
5. **Auto selects the avatar weights and text encoder separately.** It can pair 4-bit avatar weights with the 8-bit text encoder when Reserved RAM allows.
6. **Check the Reserved RAM recommendation on the start screen.** When Deepy has to leave VRAM, it can reload faster from locked RAM.
   - If you selected Bonsai, use **Settings > Performance > Keep Bonsai in Reserved RAM**. You can leave pinning disabled for Qwen4 in WanGP.
   - If you use Qwen4, **Keep Deepy in Reserved RAM** in WanGP needs about 30 GB of Reserved RAM for **Base Model** and about 55 GB for **Base Model and All Experts** alongside the avatar. Use this on PCs with 96 GB of RAM or more. Without that room it slows the avatar badly, so leave it **Disabled**. It does nothing with a cloud agent.
7. **480p answers fastest.** Higher video qualities can fall behind the voice even on fast GPUs.
8. **Keep your kernels up to date.** Choose **Upgrade** in WanGP's update script. [WGPKernels 1.9.0](INSTALLATION.md) accelerates W4A4 and W4A8 on CUDA 12.8 and 13.0. On supported CUDA 13 GPUs, it also reduces the VRAM Deepy needs to process long prompts with NVFP4 or MXFP8 routed experts. Current **GGUF kernels** speed up Deepy.
9. **Give Soulmancer the GPU.** A generation running in the background, a game or a browser playing video slows every reply. Leave the **Avatar Memory Profile** on Auto. Auto considers both VRAM capacity and whether the render uses a refiner.

If **Directions and avatar setup** takes seconds on every change of action, check **Configuration > RAM/VRAM Management > Direct Checkpoint Reads**.
**Auto - Cache First** requests buffered reads when RAM permits. Windows can still discard those pages between replies.
**Always** reuses cached pages but reads missing pages directly from the drive without adding them to the cache.
If **System disk reads** repeatedly rises by several GiB during text encoding with Profile 4, try Profile 2 when you have about
4.4 GiB of extra Reserved RAM for the W4A8 text encoder. This keeps the encoder weights in RAM and streams the layers to the GPU.

**Keeping custom actions and image references on smaller GPUs**

Clothing changes, backgrounds and specific gestures are always available. The model loads the caption layers
when the direction needs encoding and reuses their result across video steps. All modes retain custom directions.
If **Maximum Speed** looks too soft, try **Very Fast**. It increases generation size to 67% and adds ×2 upscaling.
For low system RAM, use **Bonsai 2.5** for Deepy.
For a first memory test, choose **Video KV Cache → Q4** and leave the idle settings and memory profile on **Auto**.
If you want to test the same behavior on a larger card with another profile, select **RAM (16-bit, Exact)** for
each cache and **Release VRAM** for the temporary buffers. Try Q4 for individual idle caches if RAM is tight.

The full interactive path was tested with an 8 GiB GPU limit on a larger card and ample system RAM.
An 8 GiB card paired with only 16 GiB of system RAM remains unverified for this path.

## On a Phone

The page adapts to a phone held upright: the characters at the top, the conversation below, the message box above the home bar. Open
WanGP's address with /soulmancer/ at the end from the phone's browser. Phones let a page use the microphone only over https (or on the
computer running WanGP itself): over plain http, type your messages.

## Requirements and Limits

- Deepy Prime must be enabled (Configuration > Deepy). A local language model works, as does a remote one.
- The Vidu S3 Avatar Mini and ZONOS3 Mini models are downloaded the first time they are used. Audio-only conversations need ZONOS3 Mini only.
- One live session at a time. When you use Deepy elsewhere, Soulmancer gives it back while listening or after the current turn. Speak again in Soulmancer to continue the conversation.
- The wait depends on GPU speed, memory bandwidth and how many weights fit in VRAM. When generation falls behind
  real time, longer replies need a larger buffer.
- The characters speak English.
- Vidu S3 is released under its own community license, which excludes some regions: check that your use complies with it.

---

> Applies to: The bundled Soulmancer Plugin (featured and enabled by default on GPUs with 10 GB of VRAM or more, otherwise available from Apps & PlugIn Manager) with Deepy Prime, Vidu S3 Avatar Mini and ZONOS3 Mini.
