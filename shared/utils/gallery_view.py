# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A bounded view of a gallery; indices in application state remain absolute."""


def gallery_offset(count, limit):
    return max(0, count - limit) if limit > 0 else 0


def gallery_window(paths, selected, limit, *, keep_selected=False):
    offset = gallery_offset(len(paths), limit)
    if keep_selected and 0 <= selected < len(paths):
        offset = min(offset, selected)
    visible = paths[offset:offset + limit] if limit > 0 else paths[offset:]
    return visible, selected - offset if offset <= selected < offset + len(visible) else None, offset


def retain_entries(gallery, prefix, indices, *, inplace=False):
    """Keep the selected occurrence and its settings without loading pending metadata."""
    paths = gallery[prefix + 'file_list']
    selected = gallery.get(prefix + 'selected', -1)
    retained = [paths[i] for i in indices]
    if inplace:
        paths[:] = retained
    else:
        gallery[prefix + 'file_list'] = retained
    settings_key = prefix + 'file_settings_list'
    if settings_key in gallery:
        settings = gallery[settings_key]
        retained_settings = [list.__getitem__(settings, i) if i < len(settings) else None for i in indices]
        if inplace:
            settings[:] = retained_settings
        else:
            copy = type(settings)()
            copy.extend(retained_settings)
            gallery[settings_key] = copy
    gallery[prefix + 'selected'] = indices.index(selected) if selected in indices else min(selected, len(indices) - 1)
    gallery[prefix + 'last_selected'] = gallery[prefix + 'selected'] == len(indices) - 1
