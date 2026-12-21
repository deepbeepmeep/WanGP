from functools import lru_cache
from pathlib import Path


_SYSTEM_PROMPT_DIR = Path(__file__).resolve().parent / "magic_prompt_system_prompts"
_SYSTEM_PROMPT_FILE = _SYSTEM_PROMPT_DIR / "v1.txt"


@lru_cache(maxsize=None)
def _load_sections(system_prompt_file: Path = _SYSTEM_PROMPT_FILE) -> dict[str, str]:
    sections = {}
    current = None
    lines = []
    for line in system_prompt_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and " " not in stripped:
            if current is not None:
                sections[current] = "\n".join(lines).strip()
            current = stripped[1:-1].strip().lower()
            lines = []
        else:
            lines.append(line)
    if current is not None:
        sections[current] = "\n".join(lines).strip()
    if "system" not in sections:
        raise ValueError(f"{system_prompt_file} has no [SYSTEM] section")
    return sections


IDEOGRAM4_PROMPT_ENHANCER = _load_sections()["system"]

# Ideogram 4.6: its own system prompts (the edit one adapted to WanGP); the target aspect ratio is upstream's user template, here a placeholder
_T2I_46 = _load_sections(_SYSTEM_PROMPT_DIR / "v4_6_text_to_image.txt")
IDEOGRAM46_TEXT_PROMPT_ENHANCER = _T2I_46["system"] + "\n\n" + _T2I_46["user"].replace("User idea: {{original_prompt}}", "The user message is the user idea.")
IDEOGRAM46_EDIT_PROMPT_ENHANCER = _load_sections(_SYSTEM_PROMPT_DIR / "v4_6_image_to_image.txt")["system"]
IDEOGRAM46_EDIT_VISION_PROMPT = """You read the reference images of an image edit and describe them for an art director who cannot see them. The user's edit request is: {{request}}

Each image comes with its name: "Main Ref. Image" is image 1, "Image reference no N" is image N. Report every image under a heading "image N" (with its name), in order:
- Scene: the setting and background, with colors and materials, and the lighting.
- Every person or character: position in the frame (top-left ... bottom-right, from the viewer's side), skin tone, hair (color, length, style), each garment with its color and material, accessories, expression, pose and what they hold.
- Every distinct object: what it is, its color and material, size and position.
- Text: every visible word, quoted exactly in double quotes as written (no translation, no correction), with its position, color and lettering style.
- Style: photograph, illustration, painting or 3D render, and the color palette.

Describe more closely what the request touches. Only what is visible: no guesses about names or what the edit should do. Output only the reports."""


IDEOGRAM46_PROMPT_INFOS = """
# Ideogram 4.6 Prompt Notes

Ideogram 4.6 understands plain sentences, but it follows **structured JSON captions** best: it was trained on them. Optionally, **Magic Prompt** writes the caption for you from a short idea: choose the mode that matches your task.

## Text-to-image caption

```json
{
  "high_level_description": "A clean poster for a fictional jazz festival.",
  "style_description": {
    "aesthetics": "bold, elegant, high contrast",
    "lighting": "flat studio lighting",
    "medium": "graphic_design",
    "art_style": "flat vector poster, generous whitespace",
    "color_palette": ["#101820", "#F2AA4C"]
  },
  "compositional_deconstruction": {
    "background": "A deep navy paper background.",
    "elements": [
      {"type": "text", "bbox": [80, 100, 220, 900], "text": "NIGHT GLASS", "desc": "Large amber sans-serif headline"},
      {"type": "obj", "bbox": [300, 200, 800, 800], "desc": "A black grand piano in three-quarter view"}
    ]
  }
}
```

- `compositional_deconstruction` (with `background` then `elements`) is required; `high_level_description` is recommended; `style_description` is optional.
- Style: use `photo` (with `"medium": "photograph"`) **or** `art_style`, never both. `color_palette`: uppercase `#RRGGBB`, up to 16 colors (5 per element).
- Elements are `obj` or `text`. A `text` element holds the exact words to render in `text` and their look in `desc`.
- `bbox` is optional: `[y_min, x_min, y_max, x_max]` from 0 to 1000, origin at the top left.

## Edits with reference images

With Reference Images, the prompt describes the **edit**, and refers to the images as **image 1**, **image 2**... in the order you added them. A plain request works ("put the dog from image 1 on the sofa from image 2"); the structured form is an **instruction caption**:

```json
{
  "instruction_caption": {
    "high_level_instruction": "The golden retriever from image 1 on a sandy beach instead of the lawn",
    "content_change_instructions": [{"type": "background_variation", "desc": "Replace the green lawn behind the dog from image 1 with pale sand and low blue surf."}],
    "content_that_stay_the_same": [{"type": "character_reference:character_same", "desc": "The golden retriever from image 1, its fluffy coat and red collar."}],
    "style_change_instructions": [],
    "style_that_stay_the_same": [{"type": "style_reference", "desc": "The shallow depth-of-field photographic look of image 1."}]
  }
}
```

- Name the image everything comes from, quote exact text in double quotes, and say positions in words: instruction captions have no bounding boxes.
- With **Main Ref. Image** (`KI`), the output takes the first image's shape and the pixels the edit did not change are copied back from it (*Snapback*).

## Practical tips

- WanGP sends the caption to the model compact and in the schema's key order, and skips lines starting with `#`.
- Use the **Prompt Helper** to draw boxes and edit captions or instruction captions without writing JSON.
"""


IDEOGRAM46_DEEPY_PROMPT_INFOS = ('### Prompt Format\n\nPlain text works; JSON captions work best. Text-to-image: {"high_level_description": str (recommended), "style_description": '
    '{aesthetics, lighting, photo, medium} or {aesthetics, lighting, medium, art_style} (+ optional color_palette, uppercase #RRGGBB, last; optional object), '
    '"compositional_deconstruction": {"background": str, "elements": [{"type": "obj", "bbox"?, "desc"} | {"type": "text", "bbox"?, "text": exact words, "desc"}]} (required)}. '
    'bbox: [y_min,x_min,y_max,x_max], ints 0-1000 from top left. Edits (with image_refs): refer to references as "image 1", "image 2"... in order; structured form '
    '{"instruction_caption": {"high_level_instruction": str, "content_change_instructions": [{"type","desc"}], "content_that_stay_the_same": [...], '
    '"style_change_instructions": [...], "style_that_stay_the_same": [...]}} (all five keys, lists may be empty; no bboxes; types such as object_add, '
    'object_remove, character_reference:character_modify, text_reference:text_modify, text_add, background_variation, style_transfer, color_palette, '
    'object_reference:object_same, character_reference:character_same, background_reference, style_reference). Quote exact visible text; close all JSON delimiters; no Markdown fences.')


IDEOGRAM4_PROMPT_INFOS = """
# Ideogram 4 Prompt Notes

Ideogram 4 was trained on structured JSON captions. Supply JSON directly, or optionally use **Magic Prompt** to turn a short idea into JSON. Direct plain text is not the upstream-supported prompting workflow.

## Recommended JSON Shape

Use these top-level keys in this order:

```json
{
  "high_level_description": "One or two sentences describing the whole image.",
  "style_description": {
    "aesthetics": "mood and visual keywords",
    "lighting": "lighting setup",
    "photo": "camera and lens details",
    "medium": "photograph",
    "color_palette": ["#FFFFFF", "#111111"]
  },
  "compositional_deconstruction": {
    "background": "Environment and background description.",
    "elements": [
      {"type": "obj", "bbox": [120, 260, 760, 760], "desc": "A detailed subject description."},
      {"type": "text", "bbox": [80, 100, 180, 900], "text": "EXACT WORDS", "desc": "Typography and placement description."}
    ]
  }
}
```

## Layout And Bboxes

- `compositional_deconstruction` is the most important section for spatial control.
- `bbox` uses normalized coordinates from `0` to `1000`, ordered as `[y_min, x_min, y_max, x_max]`.
- Keep each bbox aligned with its description: if an object is on the left, its `x` values should be low; if it is near the bottom, its `y` values should be high.
- Text elements should use `type: "text"` and include both the exact `text` to render and a `desc` describing font, color, size, and placement.

## Style

- In `style_description`, use either `photo` for photographic prompts or `art_style` for non-photo prompts, not both.
- Include `aesthetics`, `lighting`, and `medium` when you include `style_description`.
- Preserve style key order: `aesthetics`, `lighting`, `photo`, `medium` for photos; `aesthetics`, `lighting`, `medium`, `art_style` otherwise. Optional `color_palette` comes last.
- Use uppercase hex colors like `#1B1B2F`. Up to 16 colors can guide the whole image; up to 5 can guide one element.

## Practical Tips

- `compositional_deconstruction` is required, with `background` before `elements`. `high_level_description` is recommended; `style_description` is optional.
- Keep object descriptions positive and concrete.
- Serialize compactly when possible, with no comments or markdown fences in the prompt itself.
- If writing JSON by hand is tedious, enable **Magic Prompt** and start from a short natural-language idea.
"""
