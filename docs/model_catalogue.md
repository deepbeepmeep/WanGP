# Model catalogue and checkpoint selection

Use **Configuration → General → Model visibility** to choose a preset and edit **Selectable Generative Models** in the same panel. The counts below use **All variants** with the current built-in catalogue.

| Preset | Checked and visible |
| --- | ---: |
| All models | 332 |
| Recommended | 136 |
| Essentials | 106 |

**Checked models are visible.** Editing the checks changes the preset to **Custom**. Check or uncheck a folder to change its current members together. New models and fine-tunes start checked, even under an unchecked folder. Every variant stays in this list. **Select all** and **Clear** apply to the full list.

New configurations default to Recommended, filtered built-in profiles, highlights, Automatic and Prefer downloaded variants. Older configurations keep their existing selections with All variants and the three switches off. The list and counts update as you edit. Save the configuration to apply your changes.

- Choosing a preset replaces the current checks. Choosing Custom keeps them. A catalogue refresh keeps your saved checks.
- WanGP expands older saved folder selections once. It remembers the individual unchecked IDs in `hidden_model_types` when you save. Reinstalling a model with an ID you unchecked keeps it hidden.
- A ★ marks a recommendation. The square shows local file status. In Custom, the optional built-in accelerator and preset filter follows the last chosen preset.
- Hidden models and profiles still work in imported settings and queues. User settings and LoRA presets bypass the built-in policy. An active hidden selection can remain in its current form.
- Models Manager keeps the full file inventory. Enable **Include hidden models** to inspect a whole branch before deleting it. A visibility change alone never removes a file.
- To restore the full picker, select **All models** and **All variants**, turn off highlighting and save.

## Picking a checkpoint

| Model variants | Which formats start checked within the model selection |
| --- | --- |
| All variants | Every format, regardless of GPU preference. |
| Automatic | All hardware-matched rows. Default uses Transformer Model Quantization and Transformer Data Type. For supported checkpoints, **Prefer downloaded variants** favors a complete local option. |
| Highest quality | One checked format per recognized group, preferring Transformer Model Quantization. INT8 and FP8 can substitute for each other when the requested format is absent. |
| Lowest memory | One checked format per recognized group. The default priority is matching 4-bit formats, GGUF Q4, Q6, Q8, INT8, FP8, then 16-bit. This is a preference order, not a measured VRAM requirement. |

Outside All variants, WanGP suggests W4A8 for CUDA capability majors 8 and 9 and NVFP4 for major 12 or newer. Neither is suggested for an unknown device. For Vidu S3 Editing Mini with INT8 on an RTX 4070 Ti SUPER, Automatic checks Default and W4A8, Highest quality checks Default and Lowest memory checks W4A8. The RTX 50-series preference is NVFP4 in place of W4A8.

Editing a format checkbox switches **Model variants** to **Custom**. Changing a standalone model only switches **Model visibility** to Custom. You can also choose Custom directly to keep the current checks. WanGP remembers the last variant preset for checkpoint selection and preserves your checks after a restart.

Choose a variant preset again to restore its format suggestions while keeping model exclusions. Choosing a visibility preset resets manual edits. Normal hardware and loader requirements still apply when running a model.

In Advanced mode use **Misc. → Choose another variant** for a supported exact choice. Review the required download before submitting. In offline mode an incomplete exact choice fails with missing filenames. If the selected option or downloads change before submission, review the picker again. Restore missing assets or clear the exact selection to resolve afresh.

Exact checkpoint records cover BF16 and INT8 ConvRot under `flux3_klein` and `ltx2_25_22B_distilled`, plus Vidu S3 Editing Mini and Avatar Mini with their companion files. The picker can also choose between concrete model IDs registered in `shared/model_variants.py`. Each ID retains its own loader and support checks.

Jobs with an exact checkpoint carry a versioned `checkpoint` alongside the real `model_type` and `model_filename`. The record names approved assets, execution precision and configuration. Replay checks these against the installed definitions. It does not promise identical outputs. Old queues without that record use the original path.

## Read-only Python API

Existing list, lookup and availability methods keep their original scope. On a WanGP session the following calls opt into catalogue data.

```python
rows = session.list_model_catalogue(main_output="image", limit=10)
preview = session.resolve_model_variant("flux3_klein", dry_run=True)
print(preview["selected_option"], preview["availability"], preview["missing_assets"])
```

Filtering and grouping precede pagination. A direct ID remains inspectable even if it is absent from the picker. An unknown availability means that no safe, complete file query exists for this handler.

## Maintaining the catalogue

1. Register a definition or profile normally. Use `shared/model_catalogue.json` for optional editorial entries. For models, levels 1 and 2 leave the ID unchecked in Recommended and Essentials. Level 3 leaves it unchecked only in Essentials. These levels seed selections once and never override a saved list. A successor link is informational. Use the precise case-sensitive profile path below `profiles/` with forward slashes, spaces and extension intact.
2. Use a stable task key with one human-readable description for the API. Only entries with `recommended_for` receive a star in the picker. The recommendation seed tracks 62 proposed tasks.
3. Register equivalent picker rows in `shared/model_variants.py`. For exact checkpoints, declare a unique group and stable option keys in `shared/checkpoint_options.json`. The runtime selects the existing primary URL by unique basename. The model handler supplies the companion files. Never add download URLs or executable code to the manifest.
4. Verify identical training revision, inputs, schedule, profile behavior and required assets. Keep different step counts, LoRAs, revisions, pruned weights and architectures separate. Declare required support via `requires`. Unknown capabilities fail closed. A reviewed handler can expose a pure `checkpoint_capabilities()` mapping. Include a test with a missing companion and one with a missing backend. Run both options with the same seed and settings on the intended device before enabling a sibling.
5. Check the local inventory without starting the UI or loading weights.

```sh
python scripts/audit_model_catalogue.py --strict
python scripts/audit_model_catalogue.py --inventory --format json
```

The audit distinguishes upstream-hidden definitions, unclassified additions and possible filename siblings. Only explicit declarations can group entries. Refresh model definitions after editing policy. A failed refresh retains the last valid policy.
