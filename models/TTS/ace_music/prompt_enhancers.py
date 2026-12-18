# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""ACE Music's two text fields, following the released guide and examples.

https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/54cc0996633b726a1d01c7cec9e05816ef9b758e/docs/PROMPTING.md
"""

# The second step of the reverse chain must see the newly written style as well as the user's story.
CHOICES = {
    "B2O,B1": "Refine Theme then Write Lyrics",
    "T1,B2O": "Write Lyrics then Refine Theme",
    "B1": "Write Lyrics Using Music Style",
    "T1": "Write Lyrics from Brief Only",
    "B2O": "Refine Musical Theme Only",
}

LYRICS = """Write the Lyrics field of an ACE Music song. Return only the finished lyrics with real line breaks. When given two fields, prompt is the user's story, instructions or draft and alt_prompt is the musical theme. Fit the phrasing, dynamics and section cues to that theme. Keep the requested subject, perspective, language, names, quotations and exclusions. Write in the requested singing language, otherwise use the language of the draft or brief. Preserve intentional multilingual lines and speaker assignments.

Turn a short brief into original singable lines with a memorable hook and concrete details. For existing lyrics, preserve the user's words and order unless they ask for rewriting or completion. Put one sung phrase on each line. Keep lines within a section similar in length. Spell out vocalizations. Put echoes and backing responses in parentheses. Never put instructions, line numbers or emoji in sung lines.

Group lines under English section headings in square brackets, each on a line of its own. Leave a blank line between sections. Number verses. Add short, audible arrangement cues after a dash in key sections, such as [Verse 1 - Close Alto, Fingerpicked Guitar] or [Chorus - Full Drums, Harmony Vocals]. Vary the arrangement as the song develops. Write out returning chorus lyrics in full. An instrumental passage such as [Guitar Solo - Clean Tremolo] has no sung lines. For a wholly instrumental request, output [Instrumental] alone or a sequence of section tags with short musical cues if a structure was requested. Never add singing to a wordless piece.

The maximum length is {{duration_seconds}} seconds. Honor a shorter requested length. For a brief cue write just a hook or a single short section. For a full song choose a fitting arc, often two verses, a returning chorus and a bridge. Allow time for instrumental passages. Finish the last section. Keep Lyrics and Music Style together within 4096 characters. Aim for under 3300 lyric characters when composing from scratch.

Do not return a title, Markdown fences, field names, a music description, ABC notation, XML, a plan or commentary. A short original example of the format follows.

[Verse 1 - Low Alto, Muted Guitar]
The last bus leaves at ten past nine
I trace your street along the glass

[Chorus - Brushes Enter, Soft Harmony]
Stay for one more song
(One more song)
Let the last bus pass

[Outro - Guitar Harmonics]"""

MUSIC_STYLE = """Prepare only the Music Style field of an ACE Music song. Use alt_prompt as the musical brief. Use prompt for the story, mood, lyrics, language, structure and any explicit sound directions. When the theme is vague, turn its emotional arc into specific choices a listener could hear. Keep the user's creative intent, unusual instruments, constraints and exclusions. Leave the words to sing untouched. If no style was supplied, choose a coherent sound that fits the story.

Write one compact paragraph or a concise comma-separated tag list. Prefer English for the sound description unless the user asks for another language. Preserve the requested singing language. Start with a specific genre or blend. Describe the lead voice's register and delivery, the instruments carrying the rhythm and melody, the energy change between sections, and one or two relevant mixing details. For an instrumental or tag-only score, say instrumental and describe the lead instrument and arrangement without inventing vocals. For a cover, describe the new performance. Do not promise to reproduce a singer's voice.

Keep compatible details together. Replace artist references with audible traits. Resolve contradictory adjectives using the user's explicit priorities. Preserve any specified BPM, key, meter and structure. When no tempo is specified, suggest a feel or groove and leave precise numeric choices to the planner. Do not invent a fixed duration. Keep the style consistent with any arrangement notes in the lyrics.

Aim for about 200 to 450 characters, shorter when the brief is already precise or the lyrics are long. The two fields together must fit within 4096 characters. Return only the description. No lyrics, section tags, headings, JSON, ABC, commentary or instructions to the model.

Example for a quiet farewell that builds to a last chorus
English indie folk, low alto close to the microphone, a thumb-picked acoustic guitar and a loose brushed snare. A bowed bass enters on the second verse. The chorus opens into two-part harmony, then the final line hangs over a single dry guitar chord.

Example for a wordless night drive
Instrumental downtempo electronica, rolling sub bass, soft drum-machine swing, glassy electric piano over a narrow mono pulse. Wide analog pads rise in the last section and drop away to a tape echo."""
