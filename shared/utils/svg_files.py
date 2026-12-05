# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""SVG drawings as WanGP images: rasterized on demand where pixels are needed (resvg, at the drawing's own size), WanGP settings kept in a
<metadata id="wangp"> element of the drawing."""
import html
import json
import re

from PIL import Image

METADATA_PATTERN = re.compile(r'<metadata id="wangp">(.*?)</metadata>', re.DOTALL)
ROOT_PATTERN = re.compile(r"<svg\b[^>]*>")


def is_svg(path):
    return isinstance(path, str) and path.lower().endswith(".svg")


def read_markup(path):
    with open(path, encoding="utf-8") as reader:
        return reader.read()


def rasterize_markup(markup):
    """RGBA image of a drawing at its own size; references to files outside the drawing are dropped (never read)."""
    from shared.deepy import svg_drawing
    if references := svg_drawing.references(markup):
        markup = svg_drawing.rewrite(markup, {reference: "" for reference in references})
    return svg_drawing.rasterize(markup)


def rasterize_file(path):
    return rasterize_markup(read_markup(path))


def write_metadata(path, metadata):
    markup = METADATA_PATTERN.sub("", read_markup(path), count=1)
    root = ROOT_PATTERN.search(markup)
    if root is None:
        raise ValueError(f"{path} is not an SVG drawing")
    element = '\n<metadata id="wangp">' + html.escape(json.dumps(metadata, ensure_ascii=False), quote=False) + "</metadata>"
    with open(path, "w", encoding="utf-8") as writer:
        writer.write(markup[:root.end()] + element + markup[root.end():])


def read_metadata(path):
    match = METADATA_PATTERN.search(read_markup(path))
    return None if match is None else json.loads(html.unescape(match.group(1)))


def open_image(path):
    """A still image file as a PIL image: SVG drawings rasterized, other formats opened by PIL."""
    return rasterize_file(path) if is_svg(path) else Image.open(path)


def image_input(path):
    """The value an image input takes for a gallery file: its path, or for an SVG drawing its picture on white (Gradio's image inputs refuse SVG)."""
    if not is_svg(path):
        return path
    picture = rasterize_file(path)
    flat = Image.new("RGB", picture.size, (255, 255, 255))
    flat.paste(picture, mask=picture.getchannel("A"))
    return flat
