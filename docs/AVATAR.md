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
4. **End Session** stops the character and frees the GPU.

When you come back later, **Resume Conversation** continues your last conversation where you left off: the character remembers what
you talked about. **New Conversation** begins another one with the same cast. **Conversations**, above the conversation on the right,
lists your earlier ones, latest first, to resume or delete: in a group, the conversations of every group, each with its characters'
faces (resuming one brings its characters back on screen).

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
- **Voice**: one of five voices; click a voice to hear it.
- **Portrait**: one of the built-in portraits, or your own image. A head-and-shoulders picture facing the camera, in portrait
  orientation, works best.

Editing a built-in character saves it as a new character of yours; the built-in one stays.

**Your Name** tells the characters how to call you.

## Settings

The gear icon opens the settings:

- **Video Quality**: the size of the video. 480p answers fastest; 540p and 720p look sharper but may not keep up with real time on
  every GPU, so the character can lag behind its own voice.
- **Upscaling**: makes the video at a smaller size and brings it back up with DLSS 5 Neural Rendering (RTX GPUs on Windows), so a
  smaller GPU keeps up with the voice. **Auto** (the default) picks what suits your GPU and shows it; **Off** makes the video at full
  size; **2/3 + DLSS x1.5** and **1/2 + DLSS x2** make it at two thirds or half the size; **DLSS x2** doubles a full-size video. The
  smaller the starting size, the faster, with slightly softer details.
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
- **Avatar Weights**: the precision of the avatar's model. **Auto** (the default) picks it for your GPU and shows it. **INT8** gives
  the most faithful picture (about 24 GB of weights); **NVFP4** (RTX 50 GPUs) is faster, with smaller files; **W4A8**, the smallest
  (about 14 GB), lets 16 and 24 GB GPUs keep up, a little less faithful to the portrait. Changing it loads the avatar again at its next
  line.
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

Deepy and the avatar take turns on the GPU. If your PC has enough Reserved RAM for both, the start screen suggests keeping Deepy in
it (**Configuration > Deepy / Prompt Enhancer > Keep Deepy in Reserved RAM**): Deepy then comes back to the GPU at full speed after
the avatar speaks, so it answers sooner.

## On a Phone

The page adapts to a phone held upright: the characters at the top, the conversation below, the message box above the home bar. Open
WanGP's address with /avatar/ at the end from the phone's browser. Phones let a page use the microphone only over https (or on the
computer running WanGP itself): over plain http, type your messages.

## Requirements and Limits

- Deepy Prime must be enabled (Configuration > Deepy). A local language model works, as does a remote one.
- The Vidu S3 Avatar Mini and ZONOS3 Mini models are downloaded the first time they are used.
- One live session at a time. While it runs, Deepy is busy with it: your own Deepy chat comes back when the session ends.
- A GPU with 24 GB of VRAM or more keeps the video in real time. From 16 GB, the W4A8 weights and DLSS upscaling (both picked by Auto)
  usually keep up too; when the video falls behind, a line starts after a short delay so that it plays without stopping. Below 16 GB
  the video is made slower than real time and each line starts after a longer delay.
- The characters speak English.
- Vidu S3 is released under its own community license, which excludes some regions: check that your use complies with it.

---

> Applies to: The bundled Avatar Plugin (featured in the app bar on GPUs with 16 GB of VRAM or more, otherwise enabled from Apps & PlugIn Manager) with Deepy Prime, Vidu S3 Avatar Mini and ZONOS3 Mini.
