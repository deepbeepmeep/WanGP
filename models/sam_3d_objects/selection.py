# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Keep the original control photo and decode one aligned mask per selected subject."""
import numpy as np

from shared.utils import object_masks
from .settings import INSTANCE_COLORS


def split_mask(image, size):
    return object_masks.split_mask(image, size, INSTANCE_COLORS)


def prepare_control(video_guide, video_mask, expand_scale=0):
    """Pass the original image and its separate RGB labels at native resolution."""
    def channels_first(frames):
        if frames.ndim == 3:  # grayscale THW
            return frames.unsqueeze(0)
        return frames.permute(3, 0, 1, 2)

    photo = channels_first(video_guide)
    labels = channels_first(video_mask) if video_mask is not None else None
    if expand_scale and labels is not None and labels.any():
        import torch
        from shared.utils.utils import convert_tensor_to_image, expand_or_shrink_mask

        size = (photo.shape[3], photo.shape[2])
        masks, colors = object_masks.split_mask(convert_tensor_to_image(labels), size, INSTANCE_COLORS, with_colors=True)
        if len(masks) > len(INSTANCE_COLORS):
            raise ValueError(f"Mask expansion supports up to {len(INSTANCE_COLORS)} objects.")
        expanded = np.zeros((*photo.shape[2:], 3), dtype=np.uint8)
        # Keep the first selected subject in areas where expanded masks overlap.
        for i in reversed(range(len(masks))):
            region = expand_or_shrink_mask(masks[i].astype(np.uint8), expand_scale)
            expanded[region != 0] = colors[i] or INSTANCE_COLORS[i]
        if not expanded.any():
            raise ValueError("Shrinking removed the entire selection. Reduce the mask shrink amount.")
        labels = channels_first(torch.from_numpy(expanded).unsqueeze(0))
    return photo, None, labels, None


def inputs(photo, mask=None, *, full_frame=True, with_colors=False):
    # A blank editor submits an all-black layer even if no selection was made.
    masks, colors = object_masks.split_mask(mask, photo.size, INSTANCE_COLORS, with_colors=True) if mask is not None and mask.getbbox() else ([], [])
    if not masks:
        if "A" in photo.getbands() and photo.getchannel("A").getextrema()[0] < 128:
            masks = split_mask(photo.getchannel("A"), photo.size)
        elif full_frame:
            masks = [np.ones((photo.height, photo.width), dtype=bool)]
    rgb = np.array(photo.convert("RGB"))
    return (rgb, masks, colors or [None] * len(masks)) if with_colors else (rgb, masks)


def identities(masks, colors):
    """Keep the original mask ID through people detection, reordering and skipped palette slots."""
    known = {color: i for i, color in enumerate(INSTANCE_COLORS, 1)}
    used = {known[color] for color in colors if color in known}
    free = (n for n in range(1, len(used) + len(masks) + 1) if n not in used)
    return {id(mask): (known.get(color) or next(free), color) for mask, color in zip(masks, colors)}


def detect_people(rgb):
    from shared import magic_mask
    from shared.utils.download import process_files_def_if_needed
    from shared.utils.phase_progress import check_abort, set_phase_status

    set_phase_status("Preparing Magic Mask")
    process_files_def_if_needed(magic_mask.query_download_def())
    check_abort()
    set_phase_status("Selecting People With Magic Mask")
    # Keep one integer label per instance without the interactive editor's six-color limit.
    palette = [(i, 0, 0) for i in range(1, 101)]
    labels = magic_mask.generate_keyword_masks(rgb[None], ["person"], colorize_objects=True,
                                               color_palette=palette, progress_callback=lambda *_: check_abort())[0, :, :, 0]
    check_abort()
    masks = [labels == i for i in np.unique(labels) if i]
    if not masks:
        raise ValueError("Magic Mask found no people. Supply one mask per person and select People With Clothing.")
    return sorted(masks, key=lambda mask: np.where(mask.any(0))[0][0])


def selections(rgb, masks, mode, person_count=0):
    if mode == "objects":
        return masks, []
    if mode == "clothed":
        return [], masks or detect_people(rgb)
    count = int(person_count)
    if count < 0 or count > len(masks):
        raise ValueError("People at End cannot exceed the number of selected subjects.")
    if mode == "body" and count == len(masks):
        raise ValueError("Pick at least one object before the people.")
    if count or (mode == "body" and len(masks) == 1):
        split = len(masks) - count
        return masks[:split], masks[split:]

    people = detect_people(rgb)
    objects = []
    # Picker selections can already include one of the automatically detected people.
    # Preserve the user's outline and avoid emitting a second copy as an object.
    matched = set()
    for mask in masks:
        for i, person in enumerate(people):
            if i not in matched and (mask & person).sum() * 2 > (mask | person).sum():
                people[i] = mask
                matched.add(i)
                break
        else:
            objects.append(mask)
    return objects, people
