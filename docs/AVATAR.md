# Avatar

Talk face to face with an animated character. You speak or type; the character answers aloud, its face and body animated live as it
speaks. Deepy Prime is its mind, ZONOS3 Mini its voice and Vidu S3 Avatar its face, all running on your own GPU.

Open it from the app bar (**Avatar**), or at `/avatar/` for a full screen page.

## Starting a Conversation

1. Pick who you talk with: **Solo** for one character, **Group** for up to three together. **Change Cast** (or the people icon) opens the cast.
2. Click **Start Conversation**. The first start of a WanGP session loads the voice, the transcriber, Deepy and the avatar model, which
   takes a minute or two; the character then greets you and introduces itself.
3. Talk: hold the **Hold to Talk** button (or the **Space** key) while you speak and release it when you are done, or type a message and
   press **Enter**. You can cut in at any time: the character stops, what it had not said yet is dropped (also from the conversation
   on the right, where the line cut off keeps only what was said), and it answers what you just said.
4. **Pause** stops the characters talking: the line being said, and in a group their conversation on their own while you are silent.
   Everything stays loaded: **Resume**, or simply speak, and the conversation goes on at once.
5. **End Session** stops the character and frees the GPU.

When you come back later, **Resume Conversation** continues your last conversation where you left off: the character remembers what
you talked about. **New Conversation** begins another one with the same cast. **Conversations**, above the conversation on the right,
lists your earlier ones, latest first: in a group, the conversations of every group, each with its characters' faces. Without a
session, choosing one shows it on the right (**Resume Conversation** then continues that one); during a session, it switches to it.

## Replaying and Exporting a Conversation

None of this needs a session: the conversation shown on the right (the last one, or one chosen under **Conversations**) can be
replayed and exported at any time.

- **Replay**: the round button beside a character's line plays it again on the character's picture, with its voice (the first replay
  of a line takes a moment to prepare). The button at the bottom right of the picture lists all the lines of that character.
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

The paperclip button shares an image, a video or a sound with the characters. It goes into the cast's gallery in Deepy, and the
character can look at it, comment on it, or hold and show it on screen (for example "put on this hat" or "hold up this book").

## What the Characters Make for You

Ask a character for something WanGP can make (a picture, a video, a song or a sound) and it puts the result on its table: a row of
thumbnails below its card, with its last three items. Click one to view it or play it, with the arrows to go through the others. The
button on a thumbnail (or Keep in the viewer) copies it into your own WanGP gallery, where it stays after the conversation. A character
can also wear a picture it made, hold it up, or use it as its background.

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
  Every character speaks at the same level, whatever its voice; its emotions (a whisper, an exclamation) still make it quieter or louder.
- **Portrait**: one of the built-in portraits, or your own image. A head-and-shoulders picture facing the camera, in portrait
  orientation, works best. The character is animated in the shape of its picture, and its card on screen takes that shape too. In a
  group, the characters share the shape of the narrowest picture (wider ones are cropped at their sides): they then take turns at once.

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

The gear icon opens the settings:

- **Video Quality**: the size of the video. 480p answers fastest; 540p and 720p look sharper but may not keep up with real time on
  every GPU, so the character can lag behind its own voice.
- **Upscaling**: makes the video at a smaller size and brings it back up with DLSS 5 Neural Rendering (RTX GPUs on Windows), so a
  smaller GPU keeps up with the voice. **Auto** (the default) picks what suits your GPU and shows it: full size only on an RTX 5090
  (or a faster GPU), a smaller size brought back up by DLSS on every other GPU where DLSS 5 is installed; **Off** makes the video at full
  size; **2/3 + DLSS x1.5** and **1/2 + DLSS x2** make it at two thirds or half the size; **DLSS x2** doubles a full-size video. The
  smaller the starting size, the faster, with slightly softer details.
- **Line Playback**: when a line starts playing. **Live** plays it as it is made, after a short delay estimated so that it does not
  stop: the quickest answers when your GPU keeps up with real time. **Whole Line** makes each line in full, then plays it: a longer
  wait before each line (the status reads "preparing a line"), but it never stops or stutters. **Auto** (the default) picks Whole Line
  on GPUs with less than 20 GB of VRAM, which make the avatar slower than real time, and Live on the others.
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
- **KV Cache**: how the avatar keeps the frames it already made. INT8 (the default) takes half the memory of 16-bit, with a slightly
  different result.
- **Avatar Weights**: the precision of the avatar's model. **Auto** (the default) picks it for your GPU and your RAM and shows it:
  INT8 needs a GPU of 28 GB or more and enough Reserved RAM to hold it (a PC with 64 GB of RAM gets a 4-bit choice). **INT8** gives
  the most faithful picture (about 24 GB of weights); **NVFP4** (RTX 50 GPUs) is faster, with smaller files; **W4A8**, the smallest
  (about 14 GB), lets 16 and 24 GB GPUs keep up, a little less faithful to the portrait. Changing it loads the avatar again at its next
  line.
- **Text Encoder**: the model that reads the avatar's directions. **Auto** (the default) picks **8-bit** (about 10 GB) when your
  Reserved RAM holds it beside the avatar and Deepy, and **4-bit** (about 6.5 GB, a faster load) otherwise; 4-bit reads directions
  slightly less exactly, with no visible difference in tests. Changing it loads the avatar again at its next line.
- **Avatar Memory Profile**: how the avatar's models are kept in memory, as WanGP's memory profiles. **Auto** (the default) picks
  the profile for your GPU and shows which one; the avatar needs its models in VRAM to keep up with real time. The other profiles save
  VRAM or RAM but are slower. Changing it unloads the avatar, which loads again at its next line.

## Group Conversations

In a group, up to three characters share the screen. They answer you, and they talk with each other too: when you stay silent for a
while, they carry the conversation on. The speaking character is outlined; the others keep listening until their turn.
The first time a character speaks in a session, its video takes a few seconds to start; after that, the characters take turns in
about a second, each going on where it was.

## How Fast It Answers

The line next to the status shows how long the last answer took, from the end of what you said to the character starting to speak, and
where the time went: hearing (transcription), thinking (Deepy), voice (speech synthesis) and face (the avatar). Shorter questions and
answers come back faster. Everything shares one GPU, so other work running at the same time slows the conversation down.

## Getting the Best Speed from Your PC

The Avatar's settings start on **Auto**: they read your GPU, VRAM and RAM and pick for you. These tips explain the choices and what to change when replies feel slow.

1. **GPU speed sets the pace, VRAM sets what fits.** An **RTX 5090** animates the avatar in real time at full size. Slower or smaller GPUs keep up by making the avatar smaller and letting **DLSS 5** bring it back up: install it ([DLSS setup](DLSS5.md)), and Upscaling's Auto uses it. The start screen tells you when DLSS is missing.
2. **With 16 GB of VRAM, expect a wait, not a stutter.** At that size the video is made slower than real time, so **Line Playback** on Auto prepares each line in full before playing it: it never stops midway. Choose **Live** only if your GPU keeps up.
3. **On a low-end PC, use Bonsai 2.5 for Deepy.** In **Configuration > Deepy / Prompt Enhancer**, choose **Qwen3.8 27B** with the **Bonsai 2.5 PTQ1_0** version. It needs little RAM and VRAM (its weights take less than 6 GB), writes fast, and leaves room for the avatar.
4. **Or let a cloud agent do the thinking.** Choose **Codex**, **Claude Code** or **OpenCode** as Deepy's **LLM Engine** (same page). No language model then takes your GPU or RAM: all of it goes to the avatar. Answers take a few seconds, depending on the service, and count against your subscription.
5. **RAM decides the precision.** With **64 GB of RAM**, Auto picks the **4-bit** avatar weights and text encoder, which load faster and leave room for the rest. From **128 GB**, it keeps the more faithful **INT8**.
6. **Keep Deepy in Reserved RAM when your RAM can hold both.** Deepy and the avatar take turns on the GPU. With **Keep Deepy in Reserved RAM** (**Configuration > Deepy / Prompt Enhancer**), Deepy's model waits in locked RAM while the avatar speaks, and comes back to the GPU at full speed, so it starts answering sooner. It pays off only when your **Reserved RAM** (**Configuration > RAM/VRAM Management**, 40% of your RAM by default on Windows) holds the avatar's models and Deepy's too:
   - **Base Model**, which is all of a dense model such as Bonsai 2.5, needs a few GB more.
   - **Base Model and All Experts**, for Qwen4, needs about 22 GB more.

   The start screen suggests it, with the right choice, when yours has room. Otherwise leave it **Disabled**: the RAM it locks would be taken from the avatar's models, which then load slower. With a cloud agent it has no use.
7. **480p answers fastest.** Higher video qualities look sharper but can fall behind the voice on any GPU but the fastest.
8. **Keep your kernels up to date.** **WGPKernels 1.8.0** makes the 4-bit (W4A8) avatar several times faster, and current **GGUF kernels** speed up Deepy. The console tells you when yours are outdated.
9. **Give the Avatar the GPU.** Everything shares one GPU: a generation running in the background, a game or a browser playing video slows every reply. Leave the **Avatar Memory Profile** on Auto, which keeps the avatar in VRAM. The other profiles save memory but are much slower.

## On a Phone

The page adapts to a phone held upright: the characters at the top, the conversation below, the message box above the home bar. Open
WanGP's address with /avatar/ at the end from the phone's browser. Phones let a page use the microphone only over https (or on the
computer running WanGP itself): over plain http, type your messages.

## Requirements and Limits

- Deepy Prime must be enabled (Configuration > Deepy). A local language model works, as does a remote one.
- The Vidu S3 Avatar Mini and ZONOS3 Mini models are downloaded the first time they are used.
- One live session at a time. While it runs, Deepy is busy with it: your own Deepy chat comes back when the session ends.
- A GPU with 24 GB of VRAM or more keeps the video in real time; when it falls a little behind, a line starts after a short delay so
  that it plays without stopping. With 16 GB, the video is made slower than real time, much slower on the smaller GPUs of that size:
  each line is made in full before it plays (Line Playback), so expect a wait before each line. The speed of the GPU counts as much as
  its VRAM. Below 16 GB the waits get longer still.
- The characters speak English.
- Vidu S3 is released under its own community license, which excludes some regions: check that your use complies with it.

---

> Applies to: The bundled Avatar Plugin (featured in the app bar on GPUs with 16 GB of VRAM or more, otherwise enabled from Apps & PlugIn Manager) with Deepy Prime, Vidu S3 Avatar Mini and ZONOS3 Mini.
