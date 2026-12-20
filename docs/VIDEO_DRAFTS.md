# Resumable video drafts

A draft is a completed first pass of a two-phase video. WanGP saves a playable preview and a private checkpoint. Finalising makes another video from the checkpoint and leaves the draft reusable. The preview file and original images can be moved. Keep the same weights, LoRAs, runtime and workspace.

## Use in WanGP

1. In a local single-user session, choose **H3 FL2VA** or **H3 Ref2VA** (standard or pruned). Select **H3 Draft First**. To keep your own first-pass settings, choose **Draft First** from **General → Phases**. This selects two phases and stops after the preview. **Draft First with Tiling** is available when the model supports tiled drafts. Choose **Two Phases** to render straight through again.
2. Set the **final** resolution and generate one SDR video with native sound, one window and a fixed frame count. A 1280 × 704 target gives a 640 × 352 preview. Only the first pass runs.
3. Open the separate **Drafts** gallery tab. It shows all available cached takes for the current workspace, newest first, including after restart. Click a thumbnail to review it, then choose **Precise** or **Creative** under **Finalise draft**. Select the draft again to try the other finish. Normal videos and finished results appear in **Video / Images**.

| H3 finish | When to use it | What loads for phase two |
| --- | --- | --- |
| **Precise** | Choose this to keep faces, composition and movement close to the preview. The saved video guides the new frames. | **Ref2VA is required even for FL2VA drafts.** WanGP switches to the matching standard or pruned Ref2VA model and runs two Euler steps with Open-H3 Regenerate 2K IC, HyperFlow and LMS Sharp. |
| **Creative** | Choose this to allow more reinterpretation. Facial features, texture and small objects may change. | The draft's model and Turbo v1.3, three Euler steps at shift 6. An FL2VA draft stays on FL2VA and needs no Ref2VA weights. |

Both H3 buttons use a fixed, untiled second pass at the stored target size, normally 2× in each dimension. The preview dimensions round to the H3 grid. The buttons replace the draft's LoRA selection for this pass and preserve its audio. Keep the original components installed for checkpoint validation. The first run may also need to download the selected finish's model or LoRAs.

You can edit a queued draft creation. Preview recovery and finalisation jobs are locked to the saved draft. To change the finish, remove the queued job and select the thumbnail again in **Drafts**.

### LTX 2.5 Dev and Distilled

Select **LTX 2.5 Draft First** in **Presets**, or choose **Draft First** from **General → Phases**. Use a text prompt, set the first pass to eight steps and select the final resolution. Generate a preview, open **Drafts**, select its thumbnail and click **Finalise**. Each thumbnail identifies Dev or Distilled.

Both models use their native 2× latent upscaler and two Euler steps with sigmas 0.60, 0.30 and 0. The draft audio stays fixed. This applies to existing compatible checkpoints too. Only the video is refined, so the result can differ from a normal uninterrupted render. LTX has no style selector and needs no additional upscaling LoRA.

For 1920 × 1080 delivery, choose 1920 × 1088, then open **Options and storage** and enter `1920x1080` in the optional crop field. The centre crop removes four rows at each edge.

Missing previews and pending checkpoints appear as placeholder tiles in **Drafts**. Select a tile and choose **Recreate preview** to decode the first pass without denoising. Use **Refresh** to reload the gallery. Under **Options and storage**, **Pin** or **Unpin** changes retention. **Discard cached data** permanently removes the checkpoint and its tile. Saved video files stay on disk.

A cancelled or failed final leaves the checkpoint intact. A failed preview save can leave a pending entry until recovery or expiry. Discarding or expiring a checkpoint is permanent. The MP4 cannot restore it.

## Python and CLI

Use the same config, workspaces root and local account across processes. A standalone session has its own namespace. API and CLI calls must use the workspace that owns the checkpoint. Queue archives contain no checkpoint data.

```python
from shared.api import WanGPSession

session = WanGPSession()
settings = dict(model_type="ltx2_25_22B_distilled", resolution="1280x704",
                guidance_phases=2, num_inference_steps=8, video_length=121,
                force_fps=24, seed=42, draft_mode="create",
                prompt="A blue train crosses a stone viaduct. The camera pans right.")
print(session.get_model_schema(settings["model_type"])["metadata"]["draft"])
plan = session.plan_draft(settings)
if not plan.eligible:
    raise ValueError(plan.reason)
result = session.submit_task(settings).result()
if not result.success:
    raise RuntimeError(result.errors)
draft = result.artifacts[0].draft
print(draft.id, draft.preview_resolution, draft.cache_bytes, draft.expires_at)
```

In another process, supply the returned ID. A preview artifact carries `draft` even when no media tensors are requested. A final carries `source_draft_id`. Both paths keep ordinary files in `generated_files`.

```python
from shared.api import WanGPSession

session = WanGPSession()
info = session.get_draft(draft_id)
if info.can_finalize:
    result = session.submit_draft_final(draft_id, output_filename="selected").result()
    if not result.success:
        raise RuntimeError(result.errors)
    assert result.artifacts[0].source_draft_id == draft_id
    print(result.generated_files)
```

For H3 use `session.submit_draft_final(draft_id, draft_style="precise")` or `draft_style="creative"`. In a JSON finalisation request, add `"draft_style": "precise"` or `"draft_style": "creative"`. Omitting the style replays the original phase-two settings for compatibility. Styles are only accepted for H3 finalisation.

Use `session.list_drafts()`, `pin_draft(id, pinned=True)`, `delete_draft(id)` and `submit_draft_preview(id)` for management. The Gradio wrapper uses the same methods. The submit helpers accept `return_media=True`. Finalisation accepts `delivery_crop` and `output_filename`. Other generation settings are locked. To compare an uninterrupted baseline, set `draft_mode="off"` and apply the same crop.

Run `python wgp.py --process task.json` with the same settings as a JSON object. For a final use only `{"draft_mode":"finalize","draft_id":"<returned ID>"}` plus optional output settings. Use `"preview"` to regenerate a preview. The CLI prints the ID at successful registration.

## Storage and compatibility

The private root defaults to `~/.wangp/drafts`. Configure `draft_cache_dir`, `draft_cache_bytes` (25,000,000,000) and `draft_cache_days` (14) in `wgp_config.json`. The environment variable `WAN_GP_DRAFT_DIR` overrides the directory. Use a private local disk outside uploads, web roots, workspaces and outputs. Check OS permissions, especially on Windows. Bundles can contain sensitive prompts and reference media. Keep the directory private. Shared and network listeners are unsupported.

The index tracks reservations, pins, expiry, bytes and output links. Unpinning starts a new retention period. Expired entries and then least-recently-used unpinned entries make space. Running and queued jobs have renewable leases. The first access after restart reconciles incomplete writes. Standard generation creates no cache. Component SHA-256 checks can add significant cold-start time.

| Code | Action |
| --- | --- |
| `draft_unsupported` | Use a supported recipe or standard generation. |
| `draft_missing` | Check the account, workspace, cache root and ID. |
| `draft_expired` | Make a new draft. |
| `draft_incompatible` | Restore the original engine, model and runtime configuration. |
| `draft_asset_changed` | Restore the original weights or LoRAs and reload the model. |
| `draft_corrupt` | Restore a trusted backup or make a new draft. |
| `draft_capacity` | Free local disk space, unpin entries or increase the quota. |
| `draft_busy` | Wait for active jobs or recreate a pending preview. |

## Qualification

This branch enables experimental drafts by default for `minimax_h3_fl2va`, `minimax_h3_ref2va` and both H3 `_pruned` variants. No environment variable is needed for H3.

Untiled LTX 2.5 Dev and Distilled text drafts are enabled by default. To test additional LTX inputs or tiling, set `WAN_GP_DRAFT_MODELS` to a comma-separated list of the relevant IDs (`ltx2_25_22B_distilled`, `ltx2_25_22B`). Prompt relay, continuation, supplied soundtracks, multiple windows, HDR, control workflows and specialist variants are outside scope. Showrunner continues to use its existing workflow.

Run the following from the repository root with locally available model files. Each command runs a separate process. Use a new report directory for each resolution and pass the same `--resolution` and `--config` options to each command.

```sh
python -m scripts.check_video_draft baseline ./draft-check
python -m scripts.check_video_draft create ./draft-check
python -m scripts.check_video_draft finalize ./draft-check
```

The check compares the draft's first pass with uninterrupted generation and verifies the saved handoff, two-step finish, target geometry and unchanged draft audio. Reports include a local draft ID. Keep them out of source control.

At 1280 × 704 and 24 fps, both LTX 2.5 models were tested with 121-frame clips, 640 × 352 previews, INT8 weights and profile 4 on an RTX 4070 Ti Super. Fresh and previously saved drafts reproduced the two-step reference frames and the preview's PCM samples exactly. Uninterrupted generation retained its original frames and audio.

For H3, both finishes were tested from the same 640 × 352 FL2VA Pruned checkpoint at 24 fps. Precise loaded Ref2VA Pruned and Creative stayed on FL2VA Pruned. At 1280 × 704 the frame and audio hashes for each 124-frame result matched its corresponding experimental run exactly. This check used locally installed weights.

These are individual checks. Broader GPU schedules, tiling and content coverage remain open. No AiVS release or compatible upstream revision is claimed.
