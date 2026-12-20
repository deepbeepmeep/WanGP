# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Shared user and assistant guidance for the two released checkpoints."""
SPEECH = """### Clone a voice
Use a clean recording of one consenting speaker, ideally about ten seconds. Write the new words in the prompt.
For the closest match, enter the recording's exact words in **Reference Transcript**. Leave it empty to copy only the voice character.
A mismatched transcript can cause missed or repeated words. Use the speaker's natural language and spell out numbers when pronunciation matters.

### Timing
Speech ends naturally. **Maximum Speech Duration** limits the new audio and can cut a sentence short.
Use a different seed to vary the delivery. Output is 48 kHz mono. Label synthetic audio when sharing it.
"""

EDIT = """### Edit a recording
Choose **Edit Recording**, supply a short English or Mandarin clip and paste the full transcript. Mark the words to change.
For example, to move an appointment from Tuesday to Thursday, write `We meet on <sub targ="Thursday">Tuesday</sub>.`
You can also select **Refine** with source transcription to draft the tags. Check its transcript against the recording first.
Transcription runs locally. If you choose a remote prompt enhancer, it receives the transcript.

The model regenerates the clip. Timing, background sound and voice may shift beyond the edit. Start with one change.
Start with 10 steps (range 1–32) and guidance 1.2. More steps use more memory and take longer.
Choose **Clone Voice** for a new sentence in the same voice.
For an avatar, generate the line first, then edit its delivery here. Use the finished audio for lip sync after checking the timing.

"""
SCRIPT = """Write only the words to speak, for example `The train to London leaves at nine.`
Use ordinary punctuation for rhythm. Bracketed performance cues may be spoken aloud."""
TAGS = """In Edit Recording mode, include all unchanged words. Choose a span by wrapping it in tags.
- Replace, insert or delete words with `<sub targ="new">old</sub>`, `<ins>also</ins>` or `<del>really</del>`.
- Change an emotion with `<emo type="happy" level="3">I'm here!</emo>`. Choose happy, angry, sad, afraid, disgusted, melancholic, surprised or calm. Levels run from 1 to 3.
- Alternatively, describe the delivery with `<emo desc="quiet and tired">Good night.</emo>`.
- Adjust pitch with `<pitch, semitones=5>higher</pitch>` (±5, ±7 or ±9) or speed with `<rate, factor=0.80>slowly</rate>` (0.55–0.99 or 1.01–1.95).
- Add a pause with `<pause act="ins" level="2"/>`. Use `red` to shorten one. Levels run from 1 to 3.
- Keep the words inside emotion tags identical to the recording. Only use recordings you have permission to edit.

In Clone Voice mode, """ + SCRIPT
WRITE = """Write only one speaker's spoken words, in the requested language. If exact words are supplied, copy them verbatim.
For a brief, write a natural, concise script that matches the requested mood. No speaker names, performance cues, markup or commentary."""
REFINE = """Turn the requested change into a single complete dots.tts.edit transcript. Return only that transcript with inline tags.
Prefer the user's original transcript over automatic transcription. Keep all unedited words, punctuation and language verbatim.
Use <sub targ="replacement">original</sub> to replace words, <del>original</del> to remove, <ins>added</ins> to insert,
<emo type="happy" level="2">words</emo> for named emotions or <emo desc="soft and warm">words</emo> for delivery.
Allowed types are happy, angry, sad, afraid, disgusted, melancholic, surprised and calm. Use levels 1 to 3, default 2.
Use <pitch, semitones=5>words</pitch> for pitch (±5, ±7, ±9), <rate, factor=0.80>words</rate> for speed
(0.55 to 0.99 or 1.01 to 1.95), <pause act="ins" level="2"/> to add a pause or act="red" to shorten one.
Place tags only around the target words. Retain the original words inside emotional edits. Escape XML special characters.
Example output for changing eight to nine in The train leaves at eight. is The train leaves at <sub targ="nine">eight</sub>.
Preserve a supplied tagged transcript. Never include a summary, code fence, instruction, timing data or speaker label."""
AGENT = """48 kHz mono. audio_prompt_type A clones audio_guide. Prompt is plain speech without cues. Optional custom_settings.reference_transcript
must match the reference exactly for continuation. Omit for timbre only. Use a clean single consenting voice around 10 seconds.
duration_seconds caps new speech, natural end or truncation. Vary seed for delivery."""
AGENT_EDIT = """A1 edits an English or Mandarin audio_guide from a complete tagged prompt. Regenerates audio, timing can change.
Use 10 steps and guidance 1.2. """ + AGENT
