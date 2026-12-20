# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Optional decoder for models using FLUX.2 latents. Keep discovery independent of inference imports."""

REPO = 'DeepBeepMeep/Moss'
FOLDER = 'moss_image'
ENCODER = 'flux2/flux2_vae_bf16.safetensors'


def with_choice(definition, *, moss_image=False, shared_encoder=True):
    original = 'MOSS Image' if moss_image else 'FLUX.2'
    info = f"""**{original}** is the original decoder and uses less memory.

**MOSSFET v2** is a deeper community decoder for MOSS Image. It can sharpen fine detail, exaggerate texture or shift colors. Check smooth areas near the corners for a faint grid. Try **MOSSFET v1** for a subtler effect.

Each decoder is about 398 MB and takes longer to run. Keep the seed and settings fixed to compare final images. Previews use the original latent format."""
    if shared_encoder:
        info += ' WanGP also uses the shared FLUX.2 checkpoint (168 MB) for the encoder and latent statistics.'
    definition['system_configs'] = {
        '_id': 'vae', '_name': 'VAE', '_default_label': original + ' (Default)', '_infos': info,
        'mossfet_v2': {'name': 'MOSSFET v2', 'mossfet': 'mossfet_v2_decoder_bf16.safetensors'},
        'mossfet_v1': {'name': 'MOSSFET v1', 'mossfet': 'mossfet_v1_decoder_bf16.safetensors'},
    }
    definition['infos'] = definition.get('infos', '') + '\n\n## VAE\n' + info
    definition['deepy_infos'] = definition.get('deepy_infos', '') + (
        ' Use config="vae=mossfet_v2" or "vae=mossfet_v1" for the optional MOSSFET decoder. '
        'It can sharpen detail or shift colors. Omit the VAE choice for the original decoder.')
    return definition


def files(model_def, *, shared_encoder=True):
    """Include the shared encoder when the caller does not already supply its own."""
    files = [{'repoId': REPO, 'sourceFolderList': [FOLDER], 'fileList': [[model_def['mossfet']]]}]
    if shared_encoder:
        folder, name = ENCODER.split('/')
        files.append({'repoId': 'DeepBeepMeep/Flux2', 'sourceFolderList': [folder], 'fileList': [[name]]})
    return files
