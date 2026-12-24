# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One image task, using the same execution and cancellation contracts as WanGP's web UI."""
from __future__ import annotations

import secrets
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

from . import intelligence, templates
from .objects import automatic_repair, extract_instances
from .store import MAX_PIXELS, read_image, write_json

LANCZOS = Image.Resampling.LANCZOS


@contextmanager
def gpu(client, job, *, sam3=False):
    job.update("Waiting for GPU")
    owner = "wandini" if sam3 else "wandini_subject"
    with client.turn(job.stop.is_set):
        job.check()
        client.acquire_gpu(owner, "WanDini")
        try:
            job.check()
            yield
        finally:
            if sam3:
                job.owner.plugin.release_selection_gpu(client)
            else:
                client.release_gpu(owner, "WanDini")


def select(client, image, req, job):
    from shared.utils.download import process_files_def_if_needed
    from shared import magic_mask
    gen = {"abort_callback": job.stop.is_set}
    job.update("Checking Selection Model")
    if req.action == "subject":
        from preprocessing.rembg import assets, native
        assets.ensure_assets(gen, assets.selected_model())
        with gpu(client, job):
            job.update("Selecting Subject")
            return native.remove(image, only_mask=True, gen=gen)
    process_files_def_if_needed(magic_mask.query_download_def(), gen=gen)
    with gpu(client, job, sam3=True):
        job.update("Selecting With SAM 3.1")
        if req.points:
            _, mask = sam_prompt(image, job, points=req.points)
            return mask
        if not req.prompt.strip():
            raise ValueError("Click an object or name what to select.")
        _, frames = magic_mask.prepare_image_mask_input(image)
        masks = magic_mask.generate_keyword_masks(frames, req.prompt, progress_callback=lambda *_: job.check())
        return magic_mask.mask_to_image(masks[0]).convert("L").resize(image.size, LANCZOS)


def point_xy(point, size):
    return tuple(round(v * (d - 1)) for v, d in zip(point, size))


def addition_point(before, after, mask, point):
    """A model can place the addition off-center. Click inside the new detail."""
    import cv2
    import numpy as np

    size = tuple(max(1, round(d * min(1, 768 / max(mask.size)))) for d in mask.size)
    def frame(image):
        return np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR))

    delta = cv2.absdiff(frame(before), frame(after)).max(axis=2)
    delta = cv2.GaussianBlur(delta, (5, 5), 1.2)
    inside = np.asarray(mask.resize(size)) >= 128
    # Ignore compression noise and small lighting changes across the crop.
    outside = delta[~inside]
    threshold = max(28, min(85, np.percentile(outside, 85)*1.5)) if outside.size else 28
    change = (delta > threshold) & inside
    if change.sum() < max(9, inside.sum() * .002) or change.sum() > inside.sum() * .85:
        return point
    distance = cv2.distanceTransform(change.astype(np.uint8), cv2.DIST_L2, 5)
    x, y = point_xy(point, size)
    if distance[y, x] >= distance.max() * .35:
        return point
    # Prefer the interior of a changed region near the requested location.
    rows, cols = np.ogrid[:size[1], :size[0]]
    score = distance / (1 + ((rows-y)**2+(cols-x)**2) / max(1, inside.sum() / 3))
    y, x = np.unravel_index(score.argmax(), score.shape)
    return (float(x)/max(1, size[0]-1), float(y)/max(1, size[1]-1), 1)


def sam_prompt(image, job, *, points=None, keyword=None):
    """Keep keyword instances separate and use a click outside them as a fallback."""
    import numpy as np
    from preprocessing.sam3 import masks as sam3

    frame = np.asarray(image.convert("RGB"))

    def predict(prompt):
        return sam3.preview(frame, [prompt], progress=lambda *_: job.check())[0]

    instances = []
    if keyword:
        raw = predict(sam3.keyword_prompt(0, keyword))["out_binary_masks"]
        instances = [Image.fromarray(mask).convert("L")
                     for mask in raw.reshape(-1, image.height, image.width) if mask.any()]
        if not points or any(mask.getpixel(point_xy(points[-1], mask.size)) for mask in instances):
            return instances, None
        job.update("Selecting Object With SAM 3.1")

    prompt = sam3.relative_point_prompt(0, [p[:2] for p in points], [p[2] for p in points])
    mask = sam3.preview_mask(frame, predict(prompt), fill_hole_area=0)
    return instances, Image.fromarray(mask).convert("L")


def clean_instance(mask):
    """Drop isolated specks which would otherwise inflate the cutout's handles."""
    import cv2
    import numpy as np
    data = np.asarray(mask)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(data)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= max(1, areas[1:].max(initial=0) * .0005)
    keep[0] = False
    return Image.fromarray(keep[labels]).convert("L")


def detect(client, store, image, asset, req, job):
    """Resolve a semantic instance first, with point SAM for other objects and corrections."""
    import numpy as np
    keyword = req.prompt.strip() or "person"
    if len(keyword) > 160:
        raise ValueError("Use a short subject name, such as a person or a red car.")
    cache = job.owner.detections
    key = (asset, keyword)
    point = req.points[-1] if req.points else None
    correcting = bool(req.mask and point)
    point_result = None
    if not correcting and key not in cache:
        from shared import magic_mask
        from shared.utils.download import process_files_def_if_needed
        job.update("Checking Selection Model")
        process_files_def_if_needed(magic_mask.query_download_def(), gen={"abort_callback": job.stop.is_set})
        frame = image.copy()
        frame.thumbnail((1536, 1536))
        with gpu(client, job, sam3=True):
            job.update("Finding Subjects With SAM 3.1")
            fallback = [point] if point and not req.prompt.strip() else None
            masks, point_result = sam_prompt(frame, job, keyword=keyword, points=fallback)
        # Keep a bounded index, never a predictor or GPU tensors.
        masks.sort(key=lambda m: np.count_nonzero(np.asarray(m)), reverse=True)
        matches = []
        for mask in masks[:32]:
            job.check()
            mask = clean_instance(mask)
            matches.append(store.put(mask.resize(image.size, Image.Resampling.BILINEAR))["asset"])
        if len(cache) >= 24:
            cache.pop(next(iter(cache)))
        cache[key] = matches
    matches = cache.get(key, [])
    if correcting and not req.prompt.strip() and req.mask not in matches:
        matches = []
    if correcting:
        before = read_image(store.asset(req.mask)).convert("L")
        if before.size != image.size:
            raise ValueError("Select the subject again on this picture.")
    if not correcting or matches:
        for match in matches:
            if point:
                xy = point_xy(point, image.size)
                region = read_image(store.asset(match)).convert("L")
                if region.getpixel(xy) < 128:
                    continue
            if correcting:
                # When a second face is clicked, add its whole instance. With
                # multiple instances selected, Alt removes just that instance.
                inside = before.getpixel(xy) >= 128
                if point[2] and not inside:
                    point_result = region
                elif not point[2] and inside and req.mask not in matches:
                    remaining = ImageChops.subtract(before, region)
                    if sum(remaining.histogram()[128:]) > sum(before.histogram()[128:]) * .05:
                        point_result = region
                break
            return dict(mask=match, instances=matches, keyword=keyword)
        if not correcting and (req.prompt.strip() or not point):
            raise ValueError("No matching subject here. Try a simpler name or clear the name and click the object.")
    # Ask SAM about just the new region, so that adding e.g. a bag never
    # reinterprets an existing whole-person mask as a face.
    if point_result is not None:
        mask = point_result.resize(image.size, Image.Resampling.BILINEAR)
    else:
        prompt = req.model_copy(update={"prompt": "", "points": [(point[0], point[1], 1)]})
        mask = select(client, image, prompt, job)
    if correcting:
        mask = ImageChops.lighter(before, mask) if point[2] else ImageChops.subtract(before, mask)
    if not mask.getbbox():
        raise ValueError("No subject selected. Try another point or name the object.")
    result = dict(mask=store.put(mask)["asset"])
    if correcting and matches:
        result.update(keyword=keyword, instances=matches if result["mask"] in matches else [], group=len(matches) > 1)
    return result


def resolution(size, draft):
    # Bound denoising cost independently of the size of the original document.
    w, h = size
    side = 512 if draft else 1024
    factor = min(side / (w*h)**0.5, 2 * side / max(w, h))
    width, height = (max(256, round(d * factor / 32) * 32) for d in (w, h))
    # Rounding both sides up took a 16:9 image beyond the 1024² budget.
    if width * height > side**2:
        if width >= height:
            width = side**2 // height // 32 * 32
        else:
            height = side**2 // width // 32 * 32
    return f"{width}x{height}"


def fit_task_resolution(settings, model):
    """Keep the editor's target area within the selected template's limits."""
    from shared import resolutions as res
    requested = settings["resolution"]
    mode = res.resolution_mode(model, settings.get("guidance_phases", 1), settings.get("video_prompt_type", ""))
    maximum = res.available_resolution_budgets(model).get(mode, res.resolution_budget(model)["default"])
    minimum = res.resolution_pixels(model.get("resolution_min")) or 0
    if model.get("lock_resolutions"):
        choices = [(s, s) for s in res.locked_resolution_values(model) if res.resolution_pixels(s) <= maximum]
        if not choices:
            raise ValueError("This template has no allowed size in its current mode. Choose a different template.")
        return res.closest_resolution(requested, choices)
    width, height = res.parse_resolution(requested)
    block = res.normalize_block_size(model.get("vae_block_size", 16))
    area = max(minimum, min(width * height, maximum))
    target = res.megapixels_to_resolution(area / 1e6, f"{width}:{height}", block, model)
    w, h = res.parse_resolution(target)
    if minimum <= w * h <= maximum and not res.resolution_dimension_error(model, target):
        return target
    # Use the nearest legal aligned dimensions at the upper or lower boundary.
    candidates = [(w+i*block, h+j*block) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    legal = [f"{x}x{y}" for x, y in candidates if min(x, y) > 0 and minimum <= x*y <= maximum
             and not res.resolution_dimension_error(model, f"{x}x{y}")]
    if not legal:
        raise ValueError("This template cannot fit the picture within its size limits. Choose a different template.")
    return res.closest_resolution(requested, [(s, s) for s in legal])


def layer_prompt(req):
    names = [s.strip() for s in req.prompt.splitlines() if s.strip()]
    if not names:
        return f"Decompose this image into {req.count} layers."
    if len(names) == 1:
        names.append("The remaining background.")
    if len(names) > 12:
        raise ValueError("Choose up to 12 layers.")
    n = len(names)
    return f"Decompose this image into {n} layers with the following specifications:\n\nNumber of layers: {n}\n" + "\n".join(
        f"Layer {i}: {name}" for i, name in enumerate(names, 1))


def same_subject(mask, foreground):
    """A two-layer split can remove a different object, or everyone in a group."""
    import numpy as np
    wanted = np.asarray(mask) >= 128
    found = np.asarray(foreground.getchannel("A").resize(mask.size, Image.Resampling.BILINEAR)) >= 128
    overlap = np.count_nonzero(wanted & found)
    return overlap > .78 * max(np.count_nonzero(wanted), np.count_nonzero(found))


def split_foreground(image):
    # Ming can leave alpha 1–4 over the whole picture. Ignore that nearly
    # invisible haze without thresholding hair, glass or other soft edges.
    alpha = image.getchannel("A")
    if alpha.getextrema()[1] > 4:
        image.putalpha(alpha.point(lambda v: v if v > 4 else 0))
    return image


def split_cutout(store, original, paths, job):
    """Split visible source pixels. A cutout has no missing scene to generate."""
    import cv2
    import numpy as np

    visible = np.asarray(original.getchannel("A")) > 0
    labels = np.zeros(visible.shape, dtype=np.uint8)
    # The frontmost prediction owns each pixel, including translucent edges.
    # Never paste a model's opaque backdrop underneath a transparent subject.
    for i in range(len(paths) - 1, 0, -1):
        job.check()
        alpha = read_image(paths[i]).getchannel("A").resize(original.size, Image.Resampling.BILINEAR)
        proposed = (np.asarray(alpha) >= 128) & visible
        fresh = proposed & (labels == 0)
        # Some decompositions return several nearly identical whole subjects.
        if np.count_nonzero(fresh) > .10 * np.count_nonzero(proposed):
            labels[fresh] = i

    # If only a thin fringe remains, attach it to the neighboring parts. Preserve
    # real regions missed by the model as a separate remainder in source colors.
    remainder = visible & (labels == 0)
    if remainder.any() and labels.any():
        radius = max(2, min(12, round(max(original.size) * .012)))
        near = cv2.dilate(labels, np.ones((2*radius+1, 2*radius+1), np.uint8))
        if not (remainder & (near == 0)).any():
            labels[remainder] = near[remainder]

    parts = np.flatnonzero(np.bincount(labels[visible]))
    if len(parts) < 2:
        raise ValueError("This cutout is already separate. No distinct parts were found. Name its parts or split the original photo.")
    items = []
    for part in parts:
        job.check()
        piece = Image.new("RGBA", original.size)
        piece.paste(original, mask=Image.fromarray((labels == part) & visible))
        items.append(dict(store.fragment(piece), part=int(part)))
    return items


def lacks_detail(background, mask):
    """Look for a smooth patch inside a highly textured surface, at preview scale."""
    import cv2
    import numpy as np
    frame = background.convert("L")
    frame.thumbnail((768, 768))
    values = np.asarray(frame)
    region = (np.asarray(mask.resize(frame.size)) > 127).astype(np.uint8)
    # Skip the seam and the transition between nearby surfaces.
    inside = cv2.distanceTransform(region, cv2.DIST_L2, 3) > 10
    distance = cv2.distanceTransform(1 - region, cv2.DIST_L2, 3)
    ring = (distance > 10) & (distance < 80)
    if not inside.any() or not ring.any():
        return False
    high = cv2.absdiff(values, cv2.GaussianBlur(values, (0, 0), 1.25))
    detail = cv2.GaussianBlur(high.astype(np.float32), (0, 0), 4)
    return np.percentile(detail[inside], 80) < 1.8 and np.median(detail[ring]) > 2.5


def restore_detail(client, job, background, mask, path, seed):
    if job.req.model != "auto" or not lacks_detail(background, mask):
        return background
    job.update("Restoring Background Detail")
    settings = dict(model_type="qwen_image_21_turbo_7B", seed=seed, image_mode=1, batch_size=1, prompt_enhancer="",
                    resolution=resolution(background.size, job.req.draft), video_prompt_type="KI", image_refs=[str(path)],
                    prompt="Restore all blurred patches in the photograph. Fill in the missing texture of the "
                           "background, continuing the surrounding surfaces and fine details naturally. "
                           "Keep this empty scene and its lighting unchanged.")
    detail = read_image(submit(client, job, settings)[0]).resize(background.size, LANCZOS)
    detail.putalpha(background.getchannel("A"))
    # Ming can soften a larger area than the foreground alpha, especially
    # around fur or shadows. Feather outside the subject rather than across it.
    radius = max(background.size) / 30
    blend = mask.resize(background.size).filter(ImageFilter.GaussianBlur(radius))
    blend = blend.point(lambda v: min(255, v * 5))
    return Image.composite(detail, background, blend)


def repair_guide(crop, mask, alpha, protect=None):
    """Hide the subject's silhouette in conditioning only. Keep the precise paste mask."""
    import cv2
    import numpy as np
    # Even a thin, full-height person can cover very little of the crop.
    # Cover each island separately so the context between subjects survives.
    pixels = (np.asarray(mask) >= 16).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(pixels)
    pad = max(3, round(max(mask.size) / 100))
    for x, y, w, h, area in stats[1:]:
        if area < 16:
            continue
        if w * h < .7 * pixels.size:
            pixels[y:y+h, x:x+w] = 1
        else:
            # A diagonal or a border-spanning object needs the corners for context.
            region = pixels[y:y+h, x:x+w]
            blocks = cv2.resize(region.astype(np.float32), (6, 6), interpolation=cv2.INTER_AREA)
            region[:] = cv2.resize((blocks > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    guide = Image.fromarray(cv2.dilate(pixels, np.ones((2*pad+1, 2*pad+1), np.uint8)) * 255)
    if protect is not None:
        guide = ImageChops.subtract(guide, protect)
    crop.paste((255, 0, 0, 255), mask=guide)
    return ImageChops.lighter(alpha, guide)


def patch_inputs(image, mask, erase, *, background=False):
    # Supply context outside the requested region. Never use a VAE round-trip for those protected pixels.
    if mask.size != image.size or not mask.getbbox():
        raise ValueError("Select part of this layer first.")
    if erase:
        r = min(12, max(2, round(max(image.size) / 180)))
        mask = mask.filter(ImageFilter.MaxFilter(2*r+1)).filter(ImageFilter.GaussianBlur(r/2))
    x0, y0, x1, y1 = mask.getbbox()
    # Background fills need a wider view to infer the scale of the texture.
    span = max(x1-x0, y1-y0)
    pad = max(128, span) if background else max(80, int(span * .45))
    box = max(0, x0-pad), max(0, y0-pad), min(image.width, x1+pad), min(image.height, y1+pad)
    return image.crop(box), mask.crop(box), box


def blend_inside(mask, *, background=False):
    """Fade only the inner rim, keeping narrow strokes and soft selections."""
    import cv2
    import numpy as np

    bounds = mask.getbbox()
    if not bounds:
        return mask
    x0, y0, x1, y1 = bounds
    span = max(x1-x0, y1-y0)
    width = max(3, min(20, round(span/20))) if background else max(3, min(8, round(span/100)))
    inside = (np.asarray(mask) >= 128).astype(np.uint8)
    distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    # Normalize by the local thickness so fine details still have a solid core.
    np.clip(distance, 1, width, out=distance)
    ramp = cv2.convertScaleAbs(distance, alpha=255/width)
    peak = cv2.dilate(ramp, np.ones((2*width+1, 2*width+1), np.uint8))
    return ImageChops.darker(mask, Image.fromarray(cv2.divide(ramp, peak, scale=255)))


def match_background(before, piece, mask):
    """Reduce color and contrast jumps across a background fill on a continuous surface."""
    import cv2
    import numpy as np

    scale = min(1, 768 / max(mask.size))
    size = tuple(max(1, round(d * scale)) for d in mask.size)
    inside = (np.asarray(mask.resize(size)) > 127).astype(np.uint8)
    # Sample narrow bands on either side. Stay clear of guide artifacts at the
    # edge and of the removed subject, whose colors should never enter the fill.
    def band(selection):
        distance = cv2.distanceTransform(selection, cv2.DIST_L2, 5)
        return (distance > 4) & (distance < 24)

    source = np.asarray(before.resize(size))
    outer = source[band(1 - inside) & (source[:, :, 3] > 240), :3]
    inner = np.asarray(piece.resize(size))[band(inside), :3]
    if min(len(outer), len(inner)) < 128:
        return piece
    low, center, high = np.percentile(outer, (16, 50, 84), axis=0)
    lo, mid, hi = np.percentile(inner, (16, 50, 84), axis=0)
    if max(high - low) > 85 or max(abs(center - mid)) > 40:
        return piece  # Mixed surfaces or a genuine change of color.
    gain = np.clip(np.median((high - low + 6) / (hi - lo + 6)), .85, 1.8)
    values = np.arange(256)
    table = (values - mid[:, None]) * gain + center[:, None]
    return piece.point(np.clip(table.round(), 0, 255).astype(int).ravel().tolist() + list(range(256)))


def insert_patch(source, candidate, box, alpha, *, match_fill=False):
    piece = candidate.resize(alpha.size, LANCZOS).convert("RGBA")
    before = source.crop(box)
    if match_fill:
        piece = match_background(before, piece, alpha)
    piece.putalpha(before.getchannel("A"))
    merged = source.copy()
    merged.paste(piece, box, alpha)
    return merged


def validate_repair(source, background, mask):
    """Reject a no-op edit or leaked inpaint guide before moving the cutout."""
    import numpy as np
    size = tuple(max(1, round(d * min(1, 768 / max(mask.size)))) for d in mask.size)
    selected = np.asarray(mask.resize(size)) > 127
    if not selected.any():
        raise ValueError("Select a larger part of the picture.")
    before, after = [np.asarray(im.resize(size).convert("RGB"))[selected].astype(np.float32)
                     for im in (source, background)]
    # A regenerated subject can have a different face or clothing but retain
    # the same light and dark regions. Check alignment inside the old mask.
    change = np.abs(before - after).mean(axis=1)
    a, b = before - before.mean(0), after - after.mean(0)
    contrast = a.std() * b.std()
    similar = contrast > 20**2 and (a * b).mean() > .55 * contrast and (change < 12).mean() > .15
    if change.mean() < 12 or similar:
        raise ValueError("The subject is still visible. Try another repair method or Split scene.")
    red = (after[:, 0] > 220) & (after[:, 1] < 40) & (after[:, 2] < 40)
    if red.mean() > .1 and red.mean() > ((before[:, 0] > 220) & (before[:, 1] < 40) & (before[:, 2] < 40)).mean() + .1:
        raise ValueError("The background was incomplete. Try another repair method or Split scene.")


def submit(client, job, settings, post=None):
    job.check()
    job.update("Waiting for WanGP")
    with client.turn(job.stop.is_set):
        job.check()
        session = client.web_session(workspace=job.owner.store.workspace(client, job.req.project))
        if post:
            run = session.submit_media_postprocessing(post[0], spatial_upsampling=post[1], callbacks=job)
        else:
            if settings.get("resolution"):
                settings["resolution"] = fit_task_resolution(settings, session.get_model_def(settings["model_type"]))
            run = session.submit_task(settings, callbacks=job)
        result = job.wait(run)
    if not result.success or not result.generated_files:
        raise ValueError(" · ".join(map(str, result.errors)) or "WanGP returned no output.")
    return [Path(p) for p in result.generated_files]


def gallery_result(paths, kind, seed):
    """Keep only the stable gallery identity. File access is checked again on download."""
    from shared.utils.gallery_media import gallery_media_ids
    from shared.utils.gallery_sources import source_for_kind
    from shared.utils.utils import get_media_kind
    source = source_for_kind(kind)
    path = next((p for p in paths if p.is_file() and p.stat().st_size and get_media_kind(str(p)) == kind), None)
    if path is None:
        raise ValueError(f"WanGP did not return a file for the {source.label} gallery.")
    return {"message": "Saved in this image’s workspace.", "seed": seed,
            "media": {"id": gallery_media_ids(str(path), source.media_ids)[0], "name": path.name, "kind": kind, "wandini": True}}


def upscale_result(original, rendered, scale=2):
    """Keep the original alpha, including when a processor returns RGB or JPEG."""
    if any(abs(a * scale - b) >= 1 for a, b in zip(original.size, rendered.size)):
        raise ValueError(f"The upscaler did not return the requested {scale:g}× canvas size.")
    if original.getchannel("A").getextrema()[0] < 255:
        # Resize the original in premultiplied space. Keep its edge colors where
        # the model's RGB input met transparent black, to avoid a dark outline.
        # Nonnegative interpolation avoids opacity overshoot around soft cutouts.
        enlarged = original.resize(rendered.size, Image.Resampling.BILINEAR)
        alpha = enlarged.getchannel("A")
        edge = alpha.point(lambda value: 255 if value <= 8 else 0).filter(ImageFilter.MaxFilter(5))
        rendered.paste(enlarged, mask=edge)
        rendered.putalpha(alpha)
    return rendered


def double_asset(plugin, job, path):
    """Sharpen a layer in the background without revising the user's geometry."""
    req, store = job.req, plugin.store
    if not any(item["name"] == req.template and item["scale"] == 2 for item in templates.upscalers()):
        raise ValueError("Choose a 2× image upsampler in WanDini settings.")
    source = store.asset(req.source)
    original = read_image(source)
    if original.width * original.height * 4 > MAX_PIXELS or max(original.size) * 2 > 16384:
        raise ValueError("The next 2× image would exceed the canvas limits.")
    files = submit(plugin.deepy, job, {}, post=(str(source), req.template))
    job.check()
    result = store.put(upscale_result(original, read_image(files[0])))
    job.check()
    write_json(path, result)
    return result


def render_choices(client, job, settings):
    # Keep one image in flight at a time. Finish the renders before switching
    # to SAM so that Place doesn't swap models for every alternative.
    rendered = []
    for i in range(job.req.choices):
        job.check()
        job.choice = i + 1
        seed = (settings["seed"] + i) % (1 << 31)
        path = submit(client, job, dict(settings, seed=seed))[0]
        rendered.append((seed, path))
    return rendered


def picture_results(pictures):
    # "items" in a result are simultaneous layers, e.g. the pieces of a split.
    # Each alternative is its own complete proposal for the same revision.
    first, *others = pictures
    if others:
        first["alternatives"] = others
    return first


def process(plugin, record, job):
    req, store, client = job.req, plugin.store, plugin.deepy
    action, doc = req.action, record["doc"]
    if req.choices > 1 and action not in ("generate", "edit", "inpaint", "pin"):
        raise ValueError("Multiple choices are available for Create, Edit, Repair and Place.")
    layer = next((l for l in doc["layers"] if l["id"] == req.target), None)
    if action == "plan":
        if not req.prompt.strip():
            raise ValueError("Describe the changes to propose.")
        return intelligence.plan(client, record, req, job, store.asset(req.source) if req.inspect else None)
    if action in ("edit", "pin", "generate", "video") and not req.prompt.strip():
        raise ValueError("Describe what to make.")
    width, height = doc["width"], doc["height"]
    seed = req.seed if req.seed >= 0 else secrets.randbits(31)
    settings = dict(seed=seed, image_mode=1, batch_size=1, prompt=req.prompt, prompt_enhancer="", resolution=resolution((width, height), req.draft))

    if action == "generate":
        task = dict(templates.preset_for(plugin, action, req.template), **settings)
        return picture_results([{"items": [store.put(read_image(path))], "seed": value}
                                for value, path in render_choices(client, job, task)])

    if action in ("video", "upscale", "vector", "mesh", "expand") or (action in ("select", "pin") and req.source):
        src = store.asset(req.source)
    else:
        if not layer or not layer["asset"] or layer["locked"]:
            raise ValueError("Select an unlocked picture layer.")
        src = store.asset(layer["asset"])

    if action in ("object3d", "mesh"):
        from .objects import match_view

        if action == "object3d" and layer.get("pose") and not req.mask:
            src = store.asset(layer["pose"]["source"])
        if req.mask:
            original = read_image(src)
            mask = read_image(store.asset(req.mask)).convert("L")
            if mask.size != original.size or not mask.getbbox():
                raise ValueError("Select an object first.")
            src = store.asset(store.fragment(cutout(original, mask))["asset"])
        task = templates.preset_for(plugin, "object3d", req.template)
        task.update(image_refs=[str(src)], prompt=req.prompt or "Object", seed=seed)
        if not req.template:
            task["custom_settings"]["max_faces"] = 80000
        paths = submit(client, job, task)
        if action == "mesh":
            return gallery_result(paths, "3d", seed)
        path = next((p for p in paths if p.suffix.lower() == ".glb"), None)
        if not path:
            raise ValueError("The selected 3D template did not return a textured GLB.")
        job.update("Matching 3D View to Selection")
        key = store.put_mesh(path.read_bytes())
        front = match_view(store.mesh(key), read_image(src))
        return {"mesh": key, "front": front, "seed": seed}
    if action == "video":
        task = templates.preset_for(plugin, action, req.template)
        task.update(image_prompt_type="S", image_start=str(src), prompt=req.prompt, seed=seed, resolution=resolution((width, height), True))
        if not req.template:
            task["video_length"] = 121
        return gallery_result(submit(client, job, task), "video", seed)
    if action == "upscale":
        choice = templates.upscale_choice(req.template, req.multiplier)
        value, scale = choice["name"], choice["scale"]
        target = req.multiplier or scale
        if width * height * scale**2 > MAX_PIXELS or max(width, height) * scale > 16384:
            raise ValueError("The enlarged canvas must fit within 40 megapixels and 16,384 px per side.")
        if any(max(abs(l["x"]), abs(l["y"]), l["w"], l["h"]) * target > 65536 for l in doc["layers"]):
            raise ValueError(f"A layer would exceed the editor's size or position limits at {target:g}×.")
        original = read_image(src)
        if original.size != (width, height) or not original.getbbox():
            raise ValueError("Upscaling requires a visible picture matching the canvas size.")
        paths = submit(client, job, {}, post=(str(src), value))
        job.update("Preparing Upscaled Layer")
        enlarged = upscale_result(original, read_image(paths[0]), scale)
        size = tuple(int(d*target + .5) for d in original.size)
        if size != enlarged.size:
            job.check()
            enlarged = enlarged.resize(size, LANCZOS)
        return {"items": [store.put(enlarged)], "multiplier": target, "native_scale": scale}
    if action == "vector":
        paths = submit(client, job, {}, post=(str(src), "unlimited_svg"))
        svg = next((path for path in paths if path.suffix.lower() == ".svg"), None)
        if not svg:
            raise ValueError("Choose SVG output in the Unlimited-SVG settings.")
        folder = store.folder(req.project) / "takes"
        folder.mkdir(exist_ok=True)
        (folder / (job.id + ".svg")).write_bytes(svg.read_bytes())
        return {"svg": True}

    original = read_image(src)
    if action == "inpaint" and not req.mask:
        raise ValueError("Paint the area to repair first.")
    if action in ("erase", "lift", "pin") and not req.mask:
        raise ValueError("Select an object first.")
    if action == "pin":
        if not req.points:
            raise ValueError("Click a spot on the canvas first.")
        if req.source and original.size != (width, height):
            raise ValueError("The placement image must match the canvas.")
        # Transparent areas need an opaque guide for inpainting and segmentation.
        # Only the extracted addition is kept, never the temporary background.
        if original.getchannel("A").getextrema()[0] < 255:
            original = Image.alpha_composite(Image.new("RGBA", original.size, "#ededed"), original)
    if action in ("select", "subject", "matte"):
        if action == "select" and req.max_objects and req.prompt.strip() and not req.points:
            result = detect(client, store, original, req.source or layer["asset"], req, job)
            result["instances"] = result["instances"][:req.max_objects]
            result["mask"] = extract_instances(store, original, result["instances"], union_only=True)["mask"]
            return result
        if action == "select" and (req.individual or (req.prompt.strip() and req.points)):
            return detect(client, store, original, req.source or layer["asset"], req, job)
        if action == "matte":
            settings.pop("prompt")
            paths = submit(client, job, dict(settings, model_type="fibo2_rmbg3", image_refs=[str(src)], video_prompt_type="KI"))
            mask = read_image(paths[0]).convert("L").resize(original.size, LANCZOS)
        else:
            mask = select(client, original, req, job)
        if not mask.getbbox():
            raise ValueError("No matching pixels found. Try a different point or a more specific description.")
        return {"mask": store.put(mask)["asset"]}

    settings.update(resolution=resolution(original.size, req.draft))
    erase = action in ("erase", "lift")
    model = "ming" if action == "split" and req.model == "auto" else req.model
    protect = None
    if erase:
        mask = read_image(store.asset(req.mask)).convert("L")
        if mask.size != original.size or not mask.getbbox():
            raise ValueError("Select part of this layer first.")
        if req.protect:
            protect = read_image(store.asset(req.protect)).convert("L")
            if protect.size != original.size:
                raise ValueError("The protected area must match the source image.")
        if model == "auto":
            model = automatic_repair(mask)
    if action == "split" or (erase and model == "ming"):
        cutout_split = action == "split" and (layer.get("isolated") or original.getchannel("A").getextrema()[0] < 255)
        if cutout_split:
            # RGB-only model encoders otherwise see the old photo hidden under zero alpha.
            guide = Image.alpha_composite(Image.new("RGBA", original.size, "#ededed"), original)
            src = store.asset(store.put(guide)["asset"])
        if model == "ming":
            description = layer_prompt(req) if action == "split" else "Decompose this image into 2 layers."
            settings.update(model_type="ming_image_0_2_design_layer", video_prompt_type="KI", image_refs=[str(src)], prompt=description)
        elif req.model == "layered":
            settings.update(model_type="qwen_image_layered_20B", image_guide=str(src), video_prompt_type="V", batch_size=req.count,
                            prompt=req.prompt or "Decompose the image into separate layers.")
        else:
            raise ValueError("Choose a layer decomposition model.")
        paths = submit(client, job, settings)
        # The web session returns the individual RGBA files. Ming lists the foreground first.
        if model == "ming":
            paths.reverse()
        if len(paths) < 2:
            raise ValueError("The split did not produce multiple layers.")
        if cutout_split:
            return {"items": split_cutout(store, original, paths, job), "seed": seed, "cutout": True}
        if action == "split":
            background = read_image(paths[0])
            if model == "ming" and len(paths) == 2:
                alpha = read_image(paths[1]).getchannel("A")
                background = restore_detail(client, job, background, alpha, paths[0], seed)
            items = [store.fragment(background)]
            for path in paths[1:]:
                job.check()
                items.append(store.fragment(split_foreground(read_image(path))))
            return {"items": items, "seed": seed}
        if same_subject(mask, read_image(paths[-1])):
            background = restore_detail(client, job, read_image(paths[0]), mask, paths[0], seed)
            background = background.resize(original.size, LANCZOS)
            background.putalpha(original.getchannel("A"))
            if protect is not None:
                # Ming regenerates the entire scene, including bystanders.
                background.paste(original, mask=protect)
            validate_repair(original, background, mask)
            items = [store.put(background)]
            if action == "lift":
                items.append(store.fragment(cutout(original, mask)))
            return {"items": items, "seed": seed, "repair": "ming"}
        if req.model == "auto":
            job.check()
            job.update("Repairing Selected Area With Qwen")
            model = "turbo"
        else:
            raise ValueError("Ming separated a different subject. Choose Qwen to repair only your selection.")

    if action == "expand":
        top, bottom, left, right = req.margins
        if not any(req.margins) or min(req.margins) < 0 or max(req.margins) > 100:
            raise ValueError("Set the borders between 0 and 100 percent.")
        dx, dy = round(width*left/100), round(height*top/100)
        size = width+dx+round(width*right/100), height+dy+round(height*bottom/100)
        if size[0]*size[1] > MAX_PIXELS or max(size) > 16384:
            raise ValueError("The expanded canvas is too large.")
        settings.update(model_type="qwen_image_21_7B", image_guide=str(src), image_mode=2, video_prompt_type="V",
                        prompt=req.prompt or "Extend this scene seamlessly.", resolution=resolution(size, req.draft),
                        video_guide_outpainting=" ".join(map(str, req.margins)))
        enlarged = read_image(submit(client, job, settings)[0]).resize(size, LANCZOS)
        enlarged.paste((0,0,0,0), (dx, dy, dx+width, dy+height))
        return {"items": [store.put(enlarged)], "dx": dx, "dy": dy, "seed": seed}

    fill = action == "inpaint" and not req.prompt.strip()
    if action == "inpaint":
        # A brush selection can be thin or have holes. Use a local masked edit
        # regardless of the model preference for moving entire subjects.
        settings["model_type"] = "qwen_image_21_turbo_7B"
        replacement = req.prompt.strip() or "the missing background, continuing nearby surfaces and textures with no new objects"
        settings["prompt"] = f"Replace the red marked area with {replacement}. Match the surrounding perspective, lighting and detail."
    elif erase:
        if model not in ("qwen", "turbo"):
            raise ValueError("Choose a background repair method.")
        settings["model_type"] = "qwen_image_21_7B" if model == "qwen" else "qwen_image_21_turbo_7B"
    else:
        settings = dict(templates.preset_for(plugin, "edit", req.template), **settings)
    if erase:
        settings["prompt"] = req.prompt or "Remove the selected object completely. Reconstruct the empty background, continuing nearby surfaces and textures."
    refs = [str(store.asset(req.reference))] if req.reference else []
    if req.mask:
        if not erase:
            mask = read_image(store.asset(req.mask)).convert("L")
        crop, alpha, box = patch_inputs(original, mask, erase, background=fill)
        guide_mask = alpha
        if action == "inpaint":
            # Let the model generate through the boundary. Only the exact painted
            # coverage goes back into the layer, including all eraser exclusions.
            import cv2
            import numpy as np
            pad = min(10, max(2, round(max(crop.size) / 80)))
            guide_mask = Image.fromarray(cv2.dilate(np.asarray(alpha), None, iterations=pad))
            crop.paste((255, 0, 0, 255), mask=guide_mask)
        elif erase and model in ("qwen", "turbo"):
            # Keep neighbours out of both the padded inpaint guide and the
            # feathered paste area, even where two silhouettes touch.
            if protect is not None:
                protect = protect.crop(box)
                alpha = ImageChops.subtract(alpha, protect)
            guide_mask = repair_guide(crop, mask.crop(box), alpha, protect)
            settings["prompt"] = ("Replace the red block with the empty background. Extend the visible surroundings, surfaces, "
                                  "textures and lighting across the gap. Leave the space vacant. No new subjects, people or vehicles.")
        guide = store.asset(store.put(crop)["asset"])
        settings["resolution"] = resolution(crop.size, req.draft)
        if erase or action == "inpaint" or not req.template:
            area = store.asset(store.put(guide_mask)["asset"])
            settings.update(image_mode=2, video_prompt_type="VAGI" if refs else "VAG", image_guide=str(guide), image_mask=str(area),
                            image_refs=refs, masking_strength=1.0, denoising_strength=1.0)
        else:
            # Deepy's image editors take reference images. Give them the context
            # crop and composite only the selected pixels, even for reference-only models.
            settings["image_refs"] = [str(guide), *refs]
    else:
        settings["image_refs"] = [str(src), *refs]
    if erase:
        result = insert_patch(original, read_image(submit(client, job, settings)[0]), box, alpha)
        validate_repair(original, result, mask)
        items = [store.put(result)]
        if action == "lift":
            items.append(store.fragment(cutout(original, mask)))
        return {"items": items, "seed": seed, "repair": model}

    pictures = []
    if action == "inpaint" or (action == "edit" and req.mask and req.smart_edges):
        alpha = blend_inside(alpha, background=fill)
    for i, (value, path) in enumerate(render_choices(client, job, settings), 1):
        job.check()
        job.choice = i
        result = read_image(path)
        if action == "pin":
            # Segment at crop scale so small additions on large canvases remain visible to SAM.
            x, y = point_xy(req.points[0], original.size)
            point = ((x-box[0])/max(1, crop.width-1), (y-box[1])/max(1, crop.height-1), 1)
            result = result.resize(crop.size, LANCZOS)
            point = addition_point(crop, result, alpha, point)
            selection = req.model_copy(update={"action": "select", "prompt": "", "points": [point]})
            matte = ImageChops.multiply(select(client, result, selection, job), alpha)
            bounds = matte.getbbox()
            if not bounds:
                continue
            result.putalpha(matte)
            item = dict(store.fragment(result.crop(bounds)), frame=[*original.size, box[0]+bounds[0], box[1]+bounds[1]])
        else:
            if req.mask:
                result = insert_patch(original, result, box, alpha, match_fill=fill)
            elif layer.get("isolated"):
                # Reference edits can return opaque rectangles. Preserve the lifted silhouette.
                result = result.resize(original.size, LANCZOS)
                result.putalpha(original.getchannel("A"))
            item = store.put(result)
        pictures.append({"items": [item], "seed": value})
    if not pictures:
        raise ValueError("SAM could not isolate the addition. The rendered crop is in this image’s workspace.")
    return picture_results(pictures)


def cutout(original, mask):
    result = original.copy()
    result.putalpha(ImageChops.multiply(original.getchannel("A"), mask))
    return result
