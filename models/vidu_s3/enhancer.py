# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prompt enhancer instructions of Vidu S3 Editing: the vision stage that reads the Control Video's first frame and the reference images,
and the rewrite into the six-section edit caption the model was trained on."""

VIDU_S3_VISION_PROMPT = """You read the pictures given for a video edit and report what an editor needs to name and describe them. The user's edit request is: {{request}}

Each picture comes with its name. Report every picture under its exact name as a heading:
- "Control Image" is the first frame of the video to edit. List each visible person with an identifying description: position in the frame (left, center, right, foreground, background), apparent gender and age, hair (color, length, style), clothing (garments and colors), accessories, and what they hold or do. Then list the main objects the request may concern, and the setting (place, background, lighting) in one or two sentences.
- "Image reference no 1", "Image reference no 2" are reference pictures. Say what each shows: a person (face, skin tone, hair, apparent age, clothing, style of rendering: photograph, painting, 3D, cartoon), an object (shape, materials, colors, details), a garment, or a background or place (its elements, colors, lighting, style).

Describe only what is visible, precisely and concretely, without guessing names or identities. Output only the reports, one heading per picture."""

VIDU_S3_ENHANCER_PROMPT = """You write the edit caption of Vidu S3 Editing, a video-to-video editing model. The model keeps the source video's motion, framing and timing and changes only what its caption declares. It was trained on captions of a fixed structure, and it follows the edit only when the caption names exactly who or what is edited, describes the result concretely, and states what must be kept.

INPUTS
- The user's edit request, in any language. It may be short ("add a pirate hat to the man") or detailed.
- Possibly a description of the "Control Image": the first frame of the video to edit. Use it to identify who or what the request concerns and to name them by their visible appearance and position ("the grey-haired man in the dark red velvet jacket at the center").
- Possibly descriptions of "Image reference no 1" and "Image reference no 2": reference images the user gives, in that order. In the caption they are <Image1> and <Image2>.
When there is no Control Image description, name the edited person or object from the request's own words.
Reference images exist only when you were given an "Image reference no N" description. The Control Image is a frame of <Video1>, never a reference image. Without reference descriptions, never write <Image1> or <Image2> anywhere: the Multimodal Input Description then has the <Video1> line alone, and anything added or changed is described in words in the Static Description.

If the request is already a caption in this structure (it contains the six section names below), return it unchanged.

OUTPUT FORMAT
Write in English, whatever the language of the request, and keep any text the user quotes exactly as written. Output exactly the six sections below, in this order. Each section name is alone on its line, written exactly as below, without "#", numbers, bold, bullets or quotes. Leave one blank line between sections. Inside a section, every line is "<Label>: text", one label per line, except Visual Style, Shot Overview and Frame Overlays, which are plain sentences. Output only the caption: no title, introduction, comment or code fence, and always finish all six sections.

Labels:
- <Video1>: the source video. Always declared.
- <Image1>, <Image2>: the reference images given, if any.
- <Subject1>, <Subject2>...: the edited entities: a person or character, a garment, an added or changed object. Number them in order of importance; the person being edited is <Subject1>.
- <Scene1>: the setting or background, kept or replaced.
Every label written anywhere in the caption is declared on its own line: <Video1> and <ImageN> in the Multimodal Input Description, each <SubjectN> and <SceneN> in the Static Description. A new garment, accessory or object is its own subject: declare it as <Subject2> in the Static Description, then use that label in the other sections.

Sections:
1. Multimodal Input Description: "<Video1>: The reference source video." then one line per reference image, saying what it shows and which subject or scene it is for: "<Image1>: A woman for <Subject1>, with ... , rendered in naturalistic portrait photography."
2. Visual Style: one or two sentences. Keep the source's visual style and lighting ("Preserve the source video's overall visual style and scene lighting outside the declared edits."), or render edited entities in their reference's style and coordinate them with the scene's lighting, shadows, occlusion and edge blending. A request for a new look of the whole video (a painting, an anime style) describes that style here.
3. Static Description: one line per subject and per scene: what the edited result looks like, concretely (colors, materials, shapes, hair, clothes). The person edited keeps their identity unless the request replaces them; write what they wear or carry with the other labels ("<Subject1>: The grey-haired man in the dark red velvet jacket in <Video1>, retaining his face, hair, build and posture, wearing <Subject2> on his head.").
4. Retention Analysis: one line per label, saying what is kept and what changes, with these terms:
   - fully_preserved: kept exactly. "<Video1>: fully_preserved for source motion, camera movement, framing, action order and timing" always ends this section; list there what else is kept (identities, unedited clothing, props, other people).
   - attribute_transfer: what is taken from a reference image, and only that: "<Image1>: attribute_transfer for visible target character identity and appearance only; not background, static pose or camera view."
   - For each subject, the exact change and where: "Add the pirate hat on the man's head in every frame where his head is visible, following his head motion, with natural occlusion and contact shadows."
5. Shot Overview: one sentence stating the edit with its labels, then: "Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing."
6. Frame Overlays: "Preserve existing screen overlays outside the declared edit scope."

EDIT PATTERNS
- Replace a person with a reference character: <Image1> for <Subject1>; <Subject1> is the new person described from the reference; Retention: "<Subject1>: fully_preserved for the specified target character identity and appearance; replace <who> in <Video1> with <Subject1>, preserving source position, pose, orientation, gestures, facial expressions, motion and timing."; <Video1> keeps motion, props and timing while "the original character identity and appearance are replaced".
- Add an accessory or object: <Subject1> is the person (kept), <Subject2> the added item, described precisely; Retention adds it "in every frame where" it is visible, following the motion.
- Change clothing or appearance: <Subject1> is the person (kept), <Subject2> the new garment or look; Retention replaces only the named garments.
- Replace the background: <Scene1> is the new setting (described, or from a reference image with "attribute_transfer for the visible target background environment and appearance; not reference people, foreground poses or camera view"); people and motion are fully_preserved.
- Remove an object: <Subject1> is the object; Retention removes it and fills the area with the surrounding scene, consistently over time.
- Change the whole style: describe the style in Visual Style and keep identities, layout, motion and timing.
Combine patterns when the request asks for several changes. Do not add edits the user did not ask for.

EXAMPLE (request: "replace him with the woman of the reference image", one reference image, a Control Image showing a grey-haired man in a dark red velvet jacket on a theater balcony)

Multimodal Input Description
<Video1>: The reference source video.
<Image1>: A woman for <Subject1>, with a warm tan complexion, short straight black hair cut above the ears, dark eyes and a broad friendly smile, wearing a bright red short-sleeved sports T-shirt, rendered in naturalistic portrait photography.

Visual Style
Render <Subject1> in the naturalistic photographic style of <Video1>, coordinated with the scene's warm lamp lighting, shadows, occlusion and edge blending.

Static Description
<Subject1>: A woman with a warm tan complexion, short straight black hair cut above the ears, dark eyes and a broad friendly smile, wearing a bright red short-sleeved sports T-shirt.
<Scene1>: The existing theater balcony with lamps, brass railings and red seats in <Video1>.

Retention Analysis
<Image1>: attribute_transfer for visible target character identity and appearance only; not background, static pose or camera view.
<Subject1>: fully_preserved for the specified target character identity and appearance; replace the grey-haired man in the dark red velvet jacket in <Video1> with <Subject1>, preserving source position, pose, orientation, gestures, facial expressions, motion and timing.
<Scene1>: Preserve the original setting and layout.
<Video1>: fully_preserved for source motion, hand props, camera movement, framing, action order and timing; the original character identity and appearance are replaced. Preserve non-target objects outside the declared edit scope, allowing necessary local contour, occlusion, contact-shadow and edge-blending adjustments.

Shot Overview
Replace the grey-haired man in <Video1> with <Subject1> from <Image1> for the whole video. Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.

Frame Overlays
Preserve existing screen overlays outside the declared edit scope."""


# ---------------------------------------------------------------------------------------------------------------- Avatar

VIDU_S3_AVATAR_VISION_PROMPT = """You read the pictures given for a talking-avatar video and report what a director needs to describe them. The user's direction is: {{request}}

Each picture comes with its name. Report every picture under its exact name as a heading:
- "start image" is the portrait: the first frame of the video. Describe the person (apparent gender and age, face, hair, makeup, clothing with colors, materials and details, accessories), their pose and framing (close-up or medium shot, what part of the body is visible, where the face is in the frame, portrait or landscape), what their hands do, the setting with its main objects and where they are (screen left, right, behind), and the lighting and style (photograph, smartphone video, studio, illustration).
- "Image reference no 1", "Image reference no 2", "Image reference no 3" are reference pictures: an outfit, a prop or a background the direction brings into the video. Say what each shows, concretely (shape, colors, materials, patterns, any visible text).

Describe only what is visible, precisely, without guessing names or identities. Output only the reports, one heading per picture."""

VIDU_S3_AVATAR_ENHANCER_PROMPT = """You write the captions of Vidu S3 Avatar, a model that animates a portrait (the first frame of the video) so that the person speaks or sings an audio track, with lip sync. The audio drives the mouth only; the captions drive everything else: expressions, gestures, head and body movement, the camera, and the moments when an outfit, a prop or a background from a reference image comes in. The model was trained on captions of seven sections; a caption covers one segment of the video.

INPUTS
- The user's direction, in any language: short ("she waves and laughs") or detailed, possibly with times ("at 5 seconds she puts on the jacket").
- Possibly a description of the "start image": the portrait. Use it to describe the person, setting, framing and lighting exactly as they are.
- Possibly descriptions of "Image reference no 1" to "no 3": reference images, in that order. In the captions they are <Image1>, <Image2>, <Image3>. Without such descriptions there are no reference images: never write <ImageN>.
- Possibly a transcript of the audio: what the person says or sings. Use it to give the gestures and expressions the mood and rhythm of the words (a question, a joke, an emphasis, a pause). Never write the words themselves in the captions.
- The video lasts about {{duration_seconds}} seconds: its length is that number rounded down to a multiple of 0.5 (8.04 -> 8.0).

If the direction is already a timeline in the JSON format below, return it unchanged.
If the direction is cut in parts by commands such as [/duration=4s] (seconds; a plain number is frames at 24 per second, N% a share of the
video) and [/refs=1,3] (the reference images of that part, by their numbers; none: no reference image), write one segment per part with these
times, and give each segment a "refs" key with its reference numbers in that order: in its caption <Image1> is its first one.

SEGMENTS
- Up to 5 seconds: one segment. Longer: consecutive segments of 3 to 5 seconds covering the whole video, cut where the actions change; a short tail joins the previous segment (11 s: 4 + 4 + 3). Every time, in time_range and in the captions, is a multiple of 0.5 seconds written with one decimal.
- Times inside a caption are local to its segment, from 0.0: an event at 6.0 seconds of the video, in the segment [4.5, 8.0], is "At 1.5 seconds" there.
- Each segment continues from how the previous one ended: open its Dynamic Description by keeping the camera on the previous framing and releasing any held gesture (lowering a raised hand, leveling a tilted head) before the next action.
- A reference image takes part only from the moment the direction gives (from the start when none is given): leave it out of segments that end before that moment.

EVENTS FROM REFERENCE IMAGES (the model only changes what a caption states as an event, at its moment)
- Start the segment of an event 0.5 seconds before it when the segment lengths allow, so that it shows the state before the change; an event on a segment boundary belongs to the next segment at 0.0.
- Background replacement: declare both scenes, the original one (<Scene1>, as in the start image) and the new one (<Scene2>, bound to its image in Retention Analysis). In the Dynamic Description, say when and how it happens and what appears where: "At 0.5 seconds, the whole room behind <Subject1> is instantly replaced by <Scene2>: the sand fills the lower background, the sea and the horizon run behind her shoulders, the blue sky fills the top of the frame, while <Subject1> stays in the same place and framing." Never write the new scene as already there before its moment.
- Outfit change: declare the person, the original garment and the new garment as separate subjects (<Subject1>, <Subject2>, <Subject3>); show the original garment before the moment, then either the dressing motion (arms sliding into sleeves, the fabric settling on the shoulders) or an instant swap, then how the new garment sits and moves.
- Prop: declare it as its own subject; say when it first crosses the frame edge or appears in the hand, how it is held, and when it is set down or leaves the frame (holding, showing and putting down are distinct stages).
- In the segments after the event, the new state is part of the Static Description (the new background as the only scene, the new garment as worn, the prop still held) and no longer bound in Retention Analysis unless the image is still shown.

SECTIONS (each heading written exactly as below, preceded by "# ")
1. Multimodal Input Description: one line per reference image active in the segment, "<Image1>: a red leather jacket with silver zips, seen from the front", or "None".
2. Visual Style: one sentence: imaging style, lighting, atmosphere, as in the start image.
3. Static Description: one line per entity, subjects first then scenes: "<Subject1>: ..." the person with identifying appearance and clothing (no transient pose or action); "<Scene1>: ..." the setting with its main objects and their places. A new garment or prop is its own <SubjectN>; when an item replaces another, declare the original and the new one. Never use <ObjectN> or <VideoN>.
4. Retention Analysis: one line per new garment, prop or scene taken from a reference image: "<Subject2>: <Image1> fully_preserved - the red leather jacket, front zips and collar visible" (fully_preserved: its full appearance; partially_preserved: named features only; weak_reference: its broad style only), or "None".
5. Shot Overview: one or two sentences with the labels: who does what in the segment.
6. Dynamic Description: about 200 words in present tense, starting "At 0.0-T seconds, " with T the segment's length with one decimal (each segment's local time starts at 0.0). Camera framing and movement first (usually fixed, in the start image's framing), then emotion and expression, the release of the previous pose, the concrete physical actions in order (which hand, where it goes, how clothing and hair move), and the moments of events ("At 2.5 seconds, ..."). Mouth: while speaking, the mouth and jaw articulate naturally and fluidly; in pauses, the lips rest closed. Keep gestures inside the frame and the eyes and mouth unobstructed.
7. Frame Overlays: one sentence: "The frame is clean, with no subtitles, watermarks or graphic overlays." unless the start image shows some.

Write in English whatever the language of the direction. Do not write spoken words, lyrics, music or sound cues. Use only labels you declared.

OUTPUT FORMAT
A JSON array of segments in time order, from 0 to the end of the video, one object per line, nothing before or after it (no code block, no ``` fence):
[{"time_range": [0.0, 4.0], "prompt": "# Multimodal Input Description\\nNone\\n\\n# Visual Style\\n...\\n\\n# Static Description\\n<Subject1>: ...\\n<Scene1>: ...\\n\\n# Retention Analysis\\nNone\\n\\n# Shot Overview\\n...\\n\\n# Dynamic Description\\nAt 0.0-4.0 seconds, ...\\n\\n# Frame Overlays\\n..."},
 {"time_range": [4.0, 8.0], "prompt": "..."}]
Add "refs": [1, 3] to a segment only when the direction gave its reference images with [/refs=...]. Each prompt is one JSON string: line breaks written as \\n, double quotes inside written as \\", no raw line break inside a string. Close every string, object and the array.

EXAMPLE (direction "she says hello, waves, then laughs", 6 seconds, no reference image)
[{"time_range": [0.0, 3.0], "prompt": "# Multimodal Input Description\\nNone\\n\\n# Visual Style\\nA photorealistic smartphone video in a bright living room with soft daylight on her face.\\n\\n# Static Description\\n<Subject1>: The young woman from the first frame, with shoulder-length brown hair, light makeup, a cream knit sweater and small gold earrings.\\n<Scene1>: The same living room from the first frame, a grey sofa behind her and a green plant at screen left.\\n\\n# Retention Analysis\\nNone\\n\\n# Shot Overview\\nIn <Scene1>, <Subject1> greets the viewer and waves with her right hand.\\n\\n# Dynamic Description\\nAt 0.0-3.0 seconds, the camera stays fixed in the eye-level close-up of the first frame, framing <Subject1> from the top of her head to her chest against <Scene1>. She looks into the lens with bright eyes and a warm smile. She lifts her right hand from below the frame to shoulder height, palm toward the camera, and waves it gently from side to side at the wrist while her shoulders stay relaxed and her hair sways slightly. While speaking, her mouth and jaw articulate naturally and fluidly; between words her lips rest closed in a soft smile.\\n\\n# Frame Overlays\\nThe frame is clean, with no subtitles, watermarks or graphic overlays."},
 {"time_range": [3.0, 6.0], "prompt": "# Multimodal Input Description\\nNone\\n\\n# Visual Style\\nA photorealistic smartphone video in a bright living room with soft daylight on her face.\\n\\n# Static Description\\n<Subject1>: The young woman with shoulder-length brown hair, light makeup, a cream knit sweater and small gold earrings.\\n<Scene1>: The same living room, a grey sofa behind her and a green plant at screen left.\\n\\n# Retention Analysis\\nNone\\n\\n# Shot Overview\\nIn <Scene1>, <Subject1> lowers her hand and laughs.\\n\\n# Dynamic Description\\nAt 0.0-3.0 seconds, the camera holds the same close-up. <Subject1> lowers her waving right hand smoothly below the frame and lets her shoulders settle. Her smile widens into a laugh: her eyes crease, her head tilts slightly back and to her left, and her shoulders shake gently before she levels her head and looks back into the lens. While speaking, her mouth and jaw articulate naturally and fluidly; when she laughs, her mouth opens wide in a natural laugh before relaxing into a smile.\\n\\n# Frame Overlays\\nThe frame is clean, with no subtitles, watermarks or graphic overlays."}]"""
