# Wan2GP Plugin System

This system allows you to extend and customize the Wan2GP user interface and functionality without modifying the core application code. This document will guide you through the process of creating and installing your own Plugins.

For configuration forms shared across browser windows, use the [shared form synchronization API](FORM_SYNC.md), including draft preservation and conflict handling. Generation drafts, such as the Sample App's Prompt Copy, stay local to the invoking browser.

## Discover Apps Included with WanGP

The app bar is the main way to move between **Media Generator** and your enabled apps. Each app has an icon and a name. **More Apps** lists only the apps that do not fit when the window is narrow. Selecting an app keeps the other labels and icons in place. The icon buttons on the right open **Configuration** (**Alt+C**), **Apps & PlugIn Manager** (**Alt+P**), **Infos** (**Alt+I**) and, with Deepy Prime, **Deepy Jobs** (**Alt+J**). Infos brings the guides together with **About** as its final page.

**Media Flow** and **Showrunner** come enabled with WanGP, and so does **Soulmancer** on GPUs with 10 GB of VRAM or more. Media Flow restores, upscales and processes long videos or folders; Showrunner plans and assembles complete productions with Deepy Prime; Soulmancer lets you talk face to face with live characters animated in real time. Each app keeps its yellow **New!** badge until its own tab has been opened, even if it was already enabled. Viewing or dismissing an introduction from the app bar does not clear the badge; visits are remembered across restarts. Select one to see an illustrated introduction, then choose **Keep It** to open it or **Remove It** to hide it from your app bar. Removal hides the app immediately and stops it loading at the next startup. Your choice is saved across restarts. The introduction also appears when you first open the app through its folder URL. After a visit, it remains available from the app's **info icon** beside its ID in **Apps & PlugIn Manager**.

These apps appear in the normal **Enabled Apps & Plugins** list, where you can reorder or disable them. Disabled apps appear under **Available Locally** on the right; these apps are listed first with a subtle highlight. On a GPU with less VRAM, Soulmancer is not enabled for you, but you can enable it from **Available Locally** (see [Soulmancer](SOULMANCER.md)). Their info icons open the illustrated information cards; **Featured** appears at the top right of these apps. Restoring an app already loaded in the current session works immediately; otherwise restart WanGP after enabling it. Showrunner and Soulmancer require Deepy Prime, configured in **Configuration → Deepy / Prompt Enhancer**.

Media Flow and Showrunner have a **Full Screen** control. `/media-flow/` and `/showrunner/` on your WanGP address open the corresponding app directly in full screen. The address keeps that folder URL, which you can bookmark or share. **WanGP** returns to the same tab, preserving its form or editor. Expanding and returning reuse the existing page.

**Mask Generator** stays enabled when you upgrade WanGP. On a new installation, select **Enable** under **Available Locally** to use the [standalone video masking app](PROCESSING.md#mask-generator). Magic Mask remains available in Media Generator without the app.

**Models Manager** is always installed. Open **Configuration → Models → Manage Models & Disk Space**, beside **Selectable Generative Models**, or press **Alt+M**. Once disk usage is ready, **Models** lists generative models and finetunes, and **System** lists local Deepy and prompt enhancer variants, preprocessors, postprocessors, preview decoders and checkpoints reported by loaded plugins. Expand a family and select an entry to see its files. **Total Used** and the drive totals cover both tabs. The compact **Back to ...** link (or **Alt+M** again) returns to the screen you came from.

**Show only Installed Models** is on by default for both tabs and finetune searches. It keeps complete entries visible even when all their files are shared. A partial installation stays visible if it owns at least one byte, even when the size rounds to **0.00 GB**. Clear the checkbox beside **Refresh** to see the full inventory. Filtering leaves disk totals unchanged.

Each row counts a file as **Shared** if it has an owner outside that branch. A file used only by two variants of one model appears as **Shared** on both variants and counts once as **Unique** on the model. Models take priority over System tools. For example, when a 3D texturer reuses a model's weights, they appear as **Shared** under the texturer and **Unique** under the model unless another model also uses them.

**Delete Exclusive** removes the files marked **Unique**. On the **System** tab, this keeps all model files. On the **Models** tab, the confirmation warns you when a System tool uses files you are about to remove. The tool may need to download them again. **Delete All** also removes shared files.

After either deletion, Models Manager updates the tree and disk usage while keeping your tab, filters and expanded branches. If the selected row disappears, a nearby row takes its place on screen.

Apps and plugins use the same Plugin system described below. Developer APIs, Plugin identifiers and installation folders keep their existing names.

## Table of Contents
1.  [Plugin Structure](#plugin-structure)
    *   [Reference Plugins and Specialized APIs](#reference-plugins-and-specialized-apis)
2.  [Getting Started: Creating a Plugin](#getting-started-creating-a-plugin)
3.  [Plugin Distribution and Installation](#plugin-distribution-and-installation)
4.  [Plugin API Reference](#plugin-api-reference)
    *   [The `WAN2GPPlugin` Class](#the-wan2gpplugin-class)
    *   [Core Methods](#core-methods)
    *   [Deepy Tool Registration](#deepy-tool-registration)
    *   [Plugin toolboxes for agents](#plugin-toolboxes-for-agents)
    *   [Plugin skills](#plugin-skills)
    *   [Running Deepy Jobs](#running-deepy-jobs)
    *   [Plugin Web Apps](#plugin-web-apps)
    *   [Working with Showrunner](#working-with-showrunner)
5.  [Examples](#examples)
    *   [Example 1: Creating a New Tab](#example-1-creating-a-new-tab)
    *   [Example 2: Injecting UI Elements](#example-2-injecting-ui-elements)
    *   [Example 3: Advanced UI Injection and Interaction](#example-3-advanced-ui-injection-and-interaction)
    *   [Example 4: Accessing Global Functions and Variables](#example-4-accessing-global-functions-and-variables)
    *   [Example 5: Using Helper Modules (Relative Imports)](#example-5-using-helper-modules-relative-imports)
    *   [Example 6: Extending Deepy Prime and Deepy Zero](#example-6-extending-deepy-prime-and-deepy-zero)
6.  [Finding Component IDs](#finding-component-ids)

## Plugin Structure

Plugins are standard Python packages (folders) located within the main `plugins/` directory. This structure allows for multiple files, dependencies, and proper packaging.

The Sample App in `plugins/sample/` illustrates how to:

- Read and modify settings from the main form.
- Suspend generation and release VRAM for your own GPU work.
- Switch back to the main tab automatically.
- Start generation from a Plugin and track its progress.

A valid Plugin folder must contain at a minimum:
*   `__init__.py`: An empty file that tells Python to treat the directory as a package.
*   `plugin.py`: The main file containing your class that inherits from `WAN2GPPlugin`.

Community Plugin folder names should use the `wan2gp-` prefix, for example `wan2gp-stable-diffusion-1-4`.

Plugins may also include `plugin_info.json` for metadata shown in **Apps & PlugIn Manager**. Its optional `type` property can be a string or a list of strings. Missing `type` values default to `"app"`. Supported values are:
*   `"app"`: an application Plugin, usually with its own tab.
*   `"extension"`: a feature Plugin that does not add its own tab.
*   `"processor"`: a processing Plugin, such as a spatial upsampler today or future preprocessors/audio postprocessors.
*   `"model"`: a Plugin that provides model integrations.

### Optional Discovery Metadata

Any Plugin type can provide an `info_card` in `plugin_info.json`. This adds an info icon immediately after its ID in the first line of its enabled, available-local or downloadable card. The card does not enable the Plugin or clear its **New!** badge. Omit `info_card` to keep a simple row.

```json
{
  "name": "My App",
  "type": "app",
  "info_card": {
    "tagline": "A Short Benefit",
    "description": "Explain what users can do with this Plugin.",
    "details": "Optional requirements or practical limits.",
    "image": "assets/preview.webp",
    "image_alt": "A useful description of the preview"
  }
}
```

All card fields are optional plain text. `description` defaults to the Plugin description. Images can use HTTPS, a file inside the Plugin folder, or a shared `icons/` path. Without an image, the card uses the app icon. Downloadable catalog cards can use HTTPS images; packaged local images become available after installation. The **Featured** badge, which places a card first and highlights it in the right-hand available lists, is reserved for the apps that come with WanGP, such as Media Flow and Showrunner. WanGP ignores an `important` flag in any other Plugin's `plugin_info.json` or catalog entry: community Plugins are listed alphabetically.

Model Plugins declare their model integration in `plugin_info.json`. They may omit `plugin.py` when they only provide handlers and metadata. Use:
*   `model_handlers`: a string or list of model handler module paths. Paths beginning with `.` or `./` are relative to the Plugin package root; absolute import paths are also supported. Each module must expose a `family_handler` object, matching WanGP's built-in model handlers.
*   `defaults`: the root folder containing model definition JSON files, equivalent to WanGP's built-in `defaults/`. Paths beginning with `.` are relative to the Plugin root.
*   `profiles`: the root folder containing built-in profile JSON folders, equivalent to WanGP's built-in `profiles/`. Paths beginning with `.` are relative to the Plugin root.

Example:
```json
{
  "name": "My Model Pack",
  "type": "model",
  "model_handlers": [".models.my_family_handler"],
  "defaults": "./defaults",
  "profiles": "./profiles"
}
```

### Reference Plugins and Specialized APIs

**Reporting checkpoints to Models Manager.** Implement `query_checkpoint_inventory()` on the plugin or its registered processor. It lists **all** supported downloads, even when the extension is turned off or another variant is selected. Return or yield one entry per distinct set of checkpoints. Iterate the choices your extension offers and reuse the same per-variant definitions as the downloader. The manager must be able to call this offline without mutating settings, loading weights, or downloading anything.

```python
def query_checkpoint_inventory(self):
    for label, model in self.MODEL_CHOICES:
        for precision in self.PRECISIONS:
            yield {"name": label, "variant": precision, "download_defs": [self.model_download_def(model, precision)]}
```

A fixed-checkpoint extension can keep its existing `query_download_def()` or `query_download_defs()`. The manager calls it only if the inventory hook is absent or returns `None`; an empty inventory explicitly declares no checkpoints. Legacy queries receive `enabled_only=False` if supported. That flag does **not** enumerate other configuration values: an extension with variant-dependent downloads must implement the inventory hook. Processors registered by a plugin are discovered automatically; the plugin need not repeat their declarations.

`name` defaults to the owner's name, and `family` defaults to the processor category or **Plugin Extensions**. Set `variant` to group entries as **family → model → variant**. Entries without a variant appear directly under their family. Use `files` for exact checkpoint-relative or absolute file paths, including the individual files of a folder snapshot without a file list. Use `model_types` for whole WanGP models. To list only the transformer and its refiner at a specific precision, map the model ID to its format in `model_transformers`, for example `{"vidu_s3_avatar_mini": "int8"}`. List independently selectable encoders and common assets separately. Use `model_lora_keys` to map a model ID to model-definition keys for required LoRAs. Report only model assets that the user may remove through Models Manager.

Reference Plugins:
*   [Stable Diffusion 1.4 Model Plugin](https://github.com/deepbeepmeep/wan2gp-stable-diffusion-1-4): compact model Plugin template that adds Stable Diffusion 1.4 using MMGP-managed UNet, text encoder, and VAE components.
*   [Spatial Pixel Duplicate](https://github.com/deepbeepmeep/wan2gp-pixel-upsampler): compact reference spatial upsampler that performs exact nearest-neighbor pixel duplication and documents the handler contract.
*   [Temporal Blend](https://github.com/deepbeepmeep/wan2gp-blender-upsampler): compact reference temporal upsampler that averages neighboring frames for model-free x2 interpolation and documents the handler contract.

Specialized Plugin APIs:
*   Spatial upsamplers are documented in [Spatial Upsampler Plugin API](SPATIAL_UPSAMPLERS.md). Use this guide for post-processing upsamplers, VAE upsampler capability declarations, Plugin-discovered `spatial_upsampler_handlers`, and extension offload object registration.
*   Temporal upsamplers are documented in [Temporal Upsampler Plugin API](TEMPORAL_UPSAMPLERS.md). Use this guide for frame interpolation handlers, Plugin-discovered `temporal_upsampler_handlers`, and temporal upsampler config sections.
*   Audio processors are documented in [Audio Processor Plugin API](AUDIO_PROCESSORS.md). Use this guide for soundtrack, voice replacement, standalone audio edit handlers, Plugin-discovered `audio_processors`, and audio processor config sections.

A complete Plugin folder typically looks like this:

```
plugins/
└── my-awesome-plugin/
    ├── __init__.py         # (Required, can be empty) Makes this a Python package.
    ├── plugin.py           # (Required) Main Plugin logic and class definition.
    ├── requirements.txt    # (Optional) Lists pip dependencies for your Plugin.
    └── ...                 # Other helper .py files, assets, etc.
```

## Getting Started: Creating a Plugin

1.  **Create a Plugin Folder**: Inside the main `plugins/` directory, create a new folder for your Plugin (e.g., `my-awesome-plugin`).

2.  **Create Core Files**:
    *   Inside `my-awesome-plugin/`, create an empty file named `__init__.py`.
    *   Create another file named `plugin.py`. This will be the entry point for your Plugin.

3.  **Define a Plugin Class**: In `plugin.py`, create a class that inherits from `WAN2GPPlugin` and set its metadata attributes.

    ```python
    from shared.utils.plugins import WAN2GPPlugin

    class MyPlugin(WAN2GPPlugin):
        def __init__(self):
            super().__init__()
            self.name = "My Awesome Plugin"
            self.version = "1.0.0"
            self.description = "This Plugin adds awesome new features."
    ```

4.  **Add Dependencies (Optional)**: If your Plugin requires external Python libraries (e.g., `numpy`), list them in a `requirements.txt` file inside your Plugin folder. These will be installed automatically when a user installs your Plugin via the UI.

5.  **Enable and Test**:
    *   Start Wan2GP.
    *   Go to the **Apps & PlugIn Manager** screen.
    *   You should see your new Plugin (`my-awesome-plugin`) in the list.
    *   Under **Available Locally**, click **Install** (for a community Plugin) or **Enable** (for a bundled app). Changes are saved automatically.
    *   **Restart the Wan2GP application.** Your Plugin will now be active.

## Plugin Distribution and Installation

#### Packaging for Distribution
To share your Plugin, simply upload your entire Plugin folder (e.g., `my-awesome-plugin/`) to a public GitHub or GitLab repository.

#### Installing from the UI
Users can install your Plugin directly from the Wan2GP interface:
1.  Go to the **Apps & PlugIn Manager** screen.
2.  Under **Install from URL**, paste the full URL of your Plugin's GitHub or GitLab repository (for example `https://gitlab.com/user/my-plugin`; a link to one of its pages also works).
3.  Click **Download and Install from URL**.
4.  The system will clone the repository and install any dependencies from `requirements.txt`.
5.  After a successful installation, it appears under **Enabled Apps & Plugins**. Restart WanGP to activate it.

The Plugin manager also supports updating Plugins (if installed from git) and uninstalling them.

## Plugin API Reference

### The `WAN2GPPlugin` Class
Every Plugin must define its main class in `plugin.py` inheriting from `WAN2GPPlugin`.

```python
# in plugins/my-awesome-plugin/plugin.py
from shared.utils.plugins import WAN2GPPlugin
import gradio as gr

class MyAwesomePlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        # Metadata for the Apps & PlugIn Manager UI
        self.name = "My Awesome Plugin"
        self.version = "1.0.0"
        self.description = "A short description of what my Plugin does."
        
    def setup_ui(self):
        # UI setup calls go here
        pass
        
    def post_ui_setup(self, components: dict):
        # Event wiring and UI injection calls go here
        pass
```

### Core Methods
These are the methods you can override or call to build your Plugin.

#### `setup_ui(self)`
This method is called when your Plugin is first loaded. It's the place to declare new tabs or request access to components and globals before the main UI is built.

*   **`self.add_tab(tab_id, label, component_constructor, position=-1, *, icon=None)`**: Adds an app to the main bar. Optionally pass SVG markup as `icon`; otherwise WanGP supplies an app icon. The native Gradio tab remains available behind the app bar, so existing selection, deselection, component insertion and `main_tabs` navigation continue to work.
*   **`self.request_component(component_id)`**: Requests access to an existing Gradio component by its `elem_id`. The component will be available as an attribute (e.g., `self.loras_multipliers`) in `post_ui_setup`.
*   **`self.request_global(global_name)`**: Requests access to a global variable or function from the main `wgp.py` application. The global will be available as an attribute (e.g., `self.server_config`).

#### `post_ui_setup(self, components)`
This method runs after the entire main UI has been built. Use it to wire up events for your custom UI and to inject new components into the existing layout.

*   `components` (dict): A dictionary of the components you requested via `request_component`.
*   **`self.insert_after(target_component_id, new_component_constructor)`**: A powerful method to dynamically inject new UI elements into the page.

#### `on_tab_select(self, state)` and `on_tab_deselect(self, state)`
If you used `add_tab`, these methods will be called automatically when your tab is selected or deselected, respectively. This is useful for loading data or managing resources.

#### `on_model_change(self, state, model_type)`
This optional callback runs when the main model selection changes in the Gradio UI. `state["model_type"]` has already been updated, so Plugins can use it to refresh per-model caches, reset Plugin state, or synchronize custom UI logic.

#### Switching the Main Model
Plugins can reuse WanGP's normal model-switch flow by requesting the hidden target component and the public helper:

```python
def setup_ui(self):
    self.request_component("model_choice_target")
    self.request_component("main_tabs")
    self.request_global("switch_to_model")
```

`switch_to_model(model_type, open_media_tab=False)` returns two values: the model switch target update and a main-tab update. Wire them to `[self.model_choice_target, self.main_tabs]`. Keep `open_media_tab=False` to stay in the Plugin, or pass `True` to open the Media Generator tab.

#### `set_global(self, variable_name, new_value)`
Allows your Plugin to safely modify a global variable in the main `wgp.py` application.

#### `register_custom_settings(self, model_types, definitions)`
Adds your own generation settings to existing models. Call it in `setup_ui`.

*   `model_types`: one model type or a list of them. An architecture name (for example the base model type a family of finetunes shares) covers every model built on it.
*   `definitions`: a list of settings, each a dictionary with a unique `id`, a `label` (shown in the form), a `name` (short label used in summaries), a `type` (`text`, `int`, `float` or `dropdown`) and a `default`. Numbers may add `min`, `max` and `inc` (the step) to appear as a slider, and a `dropdown` needs `choices` as `(label, value)` pairs. Optional `model_mode` / `model_mode_not` conditions show a setting only in some of the model's modes.

```python
def setup_ui(self):
    self.register_custom_settings("my_architecture", [
        {"id": "my_plugin_refine_steps", "label": "Refinement Steps", "name": "Refine Steps", "type": "int", "default": 4, "min": 1, "max": 12, "inc": 1},
        {"id": "my_plugin_mode", "label": "Refinement Mode", "name": "Refine Mode", "type": "dropdown", "choices": [("Fast", "fast"), ("Full", "full")], "default": "fast"},
    ])
```

The settings then behave like the model's own custom settings:

*   The generation form shows them with the model's other custom settings, so your plugin needs no controls of its own for them.
*   Their values are saved with the model's settings, in queues and in the metadata of generated files, and restored from them.
*   Every generation task carries them in its `custom_settings` dictionary under each `id`, whether it comes from the form, the queue, Deepy, the API or an external agent. Read the values there rather than from your own interface state, so that a task always runs with its own values.
*   Deepy and agents discover the settings with the model and can set them; a value they send is checked against the type, bounds and choices you declared.

Limits: a model holds five custom settings in total, its own included. Settings that do not fit are ignored and reported in the console when WanGP starts, so prefix your ids with your plugin's name and keep to the settings you really need. An id the model already uses is left to the model.

#### `register_data_hook(self, hook_name, callback)`
Allows you to intercept and modify data at key points. For example, the `before_metadata_save` hook lets you add custom data to the metadata before it's saved to a file.

### Deepy Tool Registration

An enabled Plugin can expose ordinary Python callables to either Deepy runtime. Register tools in `setup_ui`; a Plugin does not need to create a tab. The Plugin manager publishes the declarations after `setup_ui` completes, and only tools belonging to enabled Plugins are visible. Plugin and tool changes require a WanGP restart, and already-open Deepy sessions do not refresh their tool catalog.

#### Deepy Prime MCP tools

```python
self.register_deepy_prime_tool(
    function,
    *,
    name=None,
    display_name=None,
    description=None,
    pause_runtime=True,
    pause_reason="tool",
    requires_file_system=False,
    private=False,
)
```

This registers `function` on Deepy Prime's in-process MCP server. FastMCP builds the input schema from the callable's type annotations, defaults, and docstring. Both synchronous and asynchronous functions are supported.

Arguments:

*   `function`: A callable using named parameters. Positional-only parameters, `*args`, and `**kwargs` are rejected.
*   `name`: Optional MCP tool name. It defaults to `function.__name__` and must match `[A-Za-z_][A-Za-z0-9_]*`.
*   `display_name`: Optional short label shown in the Deepy chat UI. It defaults to the title-cased tool name.
*   `description`: Optional model-facing description. It defaults to the function docstring.
*   `pause_runtime`: When `True`, WanGP pauses/releases Deepy's local model runtime before calling the tool so the Plugin can use its resources. Set it to `False` for lightweight CPU-only work.
*   `pause_reason`: Internal pause category reported to Deepy's runtime. Plugins normally leave this as `"tool"`. `"light_job"` suits a tool that needs little VRAM: Deepy's model stays loaded and gives up only the VRAM the tool misses.
*   `requires_file_system`: When `True`, the tool is omitted unless Deepy's filesystem-reading option is enabled. This controls discovery only; the Plugin remains responsible for validating paths and access inside the callable.

*   `private=True` limits registration to Prime jobs started by this Plugin through `self.deepy.run()`. Ordinary chat, other Plugins and external MCP clients cannot discover or call it. Tools intended for any agent remain public by default.

The helper returns the original callable. A Prime tool name cannot replace a built-in MCP tool or a public Plugin tool. Two Plugins may use the same private tool name.

#### Instructions for a Plugin's own Prime jobs

In `setup_ui`, use `register_deepy_prime_instructions` for rules shared by this Plugin's jobs. Calls append paragraphs in order. Each job's `instructions` follow them. Both stay in the system prompt across compaction and leave when the job ends. Deepy Zero ignores them.

```python
self.register_deepy_prime_instructions("Ask for review before finalizing a draft.")
self.register_deepy_prime_tool(self.submit_draft, private=True)
```

Keep changing data in the request. Local Prime can reuse the system prompt and tools checkpoint when the model, settings, rendered instructions and tools still match. Each Plugin keeps its latest checkpoint in host RAM for ten minutes after the job ends, separate from ordinary chat and saved conversation caches. Unload clears these caches. A Plugin with an explicit Unload button can call `self.deepy.clear_cached_checkpoints()` after stopping its jobs. This affects **all** Plugins and ordinary chat. Saved messages remain available.

#### Deepy Zero native tools

```python
self.register_deepy_zero_tool(
    function,
    *,
    name=None,
    display_name=None,
    description=None,
    parameters=None,
    pause_runtime=True,
    pause_reason="tool",
    requires_file_system=False,
)
```

This registers a synchronous callable in Deepy Zero's native tool list. `name`, `display_name`, `description`, `pause_runtime`, `pause_reason`, and `requires_file_system` have the same meanings as for Prime. Zero functions must be synchronous.

`parameters` is an optional dictionary keyed by exact Python parameter name. Each value may contain:

*   `description`: Model-facing explanation of the argument.
*   `type`: Optional JSON-schema type override. Without it, Zero infers `string`, `integer`, `number`, `boolean`, `array`, or `object` from the Python annotation.
*   `required`: Optional Boolean override. Without it, parameters without a Python default are required and parameters with a default are optional.
*   Any additional JSON-schema properties that should be advertised to the model, such as `enum`, `minimum`, `maximum`, `items`, or `maxItems`.

Unknown parameter names are rejected during Plugin setup. A Zero tool name cannot replace a built-in Zero tool or one registered by another enabled Plugin.

#### Shared callable contract

The same bound method may be registered once for Prime and once for Zero, even with the same name; the two namespaces are independent. At invocation time WanGP passes tool arguments as keyword arguments. Prime's MCP layer validates its generated schema. Zero checks required values, while other schema constraints guide the model; a Zero callable must still validate semantic limits and untrusted input. Return a JSON-serializable value such as a dictionary, list, string, number, Boolean, or `None`. Unhandled exceptions are reported to Deepy as tool failures.

Registration happens before requested WanGP globals and Gradio components are injected, but the bound method runs later and may use attributes requested with `request_global`. Tool functions run in Deepy's backend worker rather than a Gradio event callback, so they should not mutate Gradio components directly.

#### Plugin toolboxes for agents

A Plugin with several related functions can publish them as one toolbox instead of separate tools. Every agent reaches it through the `wangp_plugins` tool: MCP clients, Deepy Prime and Deepy Python scripts (`wangp.plugins()`, `wangp.plugin(plugin, action, ...)`). Agents discover it step by step, so an enabled toolbox costs only one line in their context until it is used:

1.  The `wangp_plugins` description lists one summary line per toolbox.
2.  `wangp_plugins(plugin="<id>")` returns the toolbox guide and its actions with their call signatures.
3.  `wangp_plugins(plugin, action, arguments=null)` returns the action's contract: description, argument schema, example and routing.
4.  `wangp_plugins(plugin, action, arguments={...})` runs it.

```python
def setup_ui(self):
    self.register_deepy_toolbox("One line: what the Plugin does and for which media.", guide="How to choose and combine the actions.")
    self.register_deepy_action(self.list_presets, uses_gpu=False, summary="List the presets.")
    self.register_deepy_action(self.process, summary="Process a file or a folder.", paths={"source": "read", "output": "write"},
                               routing="Processing a whole folder of clips", instead_of="wangp_postprocess")

def process(self, ctx, source: str | list[str], output: str | None = None, strength: float = 1.0) -> dict:
    """Process the media at source and return the result."""
    ...
```

`register_deepy_toolbox(summary, *, guide="", toolbox_id=None, display_name=None, private=False)` declares the toolbox once. Its identifier defaults to the Plugin folder name and its display name to the Plugin name. Set `private=True` to reserve the entire toolbox for this Plugin's own Prime jobs.

`register_deepy_action(function, *, name=None, summary=None, description=None, parameters=None, example=None, uses_gpu=True, paths=None, routing="", instead_of="", scripts=True, listed=True, private=False)` adds an action.

*   `private=True` restricts an individual action in a public toolbox to this Plugin's own Prime jobs. Only those jobs receive its routing hints, contract and callable. A toolbox without any visible actions is omitted.
*   `listed=False` hides the action in discovery. Any agent with access can still call it by name.

*   `function(ctx, **arguments)` is synchronous and takes the call context as its first parameter. The argument schema comes from the type hints, the description from the docstring.
*   `parameters`: optional per-argument JSON-schema entries (`description`, `enum`, `minimum`, ...) merged into the derived schema. An entry with its own `type`, `anyOf` or `enum` replaces the derived one.
*   `uses_gpu`: Deepy releases the GPU before every call of the action, so that the generations the action submits can run. Without that release, a generation submitted by the Plugin would wait for Deepy, which is waiting for the Plugin. Leave it `True` unless the action never runs GPU work. Discovery and contract reads never release Deepy.
*   `paths`: argument roles, `"read"` or `"write"`. Before the call, WanGP turns Gallery media ids and `@alias` paths into absolute paths and checks them against the caller's file access. Folders and wildcard patterns (`@documents/clips/*.mp4`) are accepted; the folder part is authorized and the pattern is kept for the Plugin to expand.
*   `routing`: when to choose this action. WanGP adds it to the agents' instructions, so a request is routed to the Plugin without hand-written prompt changes. `instead_of` names a WanGP tool the action competes with, such as `wangp_postprocess`, whose discovery then mentions the action.
*   `scripts=False` keeps an action out of Deepy Python scripts (for example one that stops a job).

The context `ctx` gives:

*   `ctx.state` and `ctx.session`: the caller's WanGP state and API session. Tasks submitted with `ctx.session.submit_task(...)` join the caller's queue; WanGP starts Deepy's browser queue for them.
*   `ctx.progress(done=None, total=None, text="")`: progress on the caller's tool card (Deepy) or job (MCP), at most three updates per second.
*   `ctx.cancelled()`: true once the caller stops: the Deepy chat Stop button, or `cancel_job` on a background job.
*   `ctx.call(tool, arguments)`: another WanGP tool, run on the action's thread. Its arguments and result name files as the caller does (`@outputs/...`): `ctx.resolve(path)` gives a file's real path. A GPU tool releases Deepy first. In Deepy, a generation run this way shows its steps on the status bar and moves the action's progress bar within its current item (report `done`/`total` items with `ctx.progress` before each one).
*   `ctx.can_write(path)`, `ctx.outputs_dir`, `ctx.virtualize(path)` and `ctx.resolve(path)`: the caller's write access, WanGP's outputs folder, the caller's name for a path and the real path of a name.

An action returns a dictionary. Its `status` defaults to `done`; use `stopped` or `error` for other outcomes. A `gr.Error` raised by shared validation code reaches the agent as a tool error. MCP clients may pass `wait=false` to run an action as a background job followed with `wangp_session` `get_job`, `wait_jobs` and `cancel_job`. The bundled Media Flow Plugin is a complete example: it exposes its templates by task and runs them on single files, folders or wildcard batches.

#### Plugin skills

A skill is a Markdown method that Deepy Prime and MCP agents read when a task calls for it, like WanGP's own `wangp://skills/...` (Deepy Zero does not read skills). A Plugin ships its skills in its own folder, one folder per skill, and WanGP serves them while the Plugin is enabled; no registration call is needed:

```
plugins/my_plugin/
    plugin.py
    skills/
        comic-pages/SKILL.md   # general skill: wangp://skills/comic-pages
        inking/SKILL.md        # toolbox skill: wangp://skills/my_plugin/inking
```

Each `SKILL.md` starts with front matter giving the `name` (the folder's name, lowercase and hyphenated) and a `description` of what the skill covers, followed by the Markdown body. Whether it has a `routing` line decides who reads it:

```markdown
---
name: comic-pages
description: Lay out comic pages and strips from generated panels.
routing: Drawing a comic page or strip
---
```

*   **General skill (with `routing`):** it extends Deepy for every conversation. It is served as `wangp://skills/<name>` and listed with WanGP's skills. Its routing line joins the agents' instructions ("Drawing a comic page or strip: read wangp://skills/comic-pages"), at the cost of that one line in every session. A name already used by WanGP or another enabled Plugin is refused.
*   **Toolbox skill (without `routing`):** it is the method for the Plugin's own toolbox and jobs, for example how to plan, which templates to choose and how to review results. It is served as `wangp://skills/<plugin folder>/<name>`, outside the skills listing. The toolbox discovery (`wangp_plugins(plugin="<id>")`) names it next to the guide, and a job's `instructions` can name it too, so agents read it only when they use the Plugin.

Prefer toolbox skills. Write a general skill only when the method helps outside the Plugin's own toolbox.

### Running Deepy Jobs

A Plugin can also send its own request to Deepy, with media, and follow its progress. `self.deepy` gives the Plugin's Deepy client in the WanGP web UI (it raises an error before the UI has started or in command-line runs).

```python
clips = self.deepy.gallery(kind="video")
with self.deepy.run("Cut a 10 s trailer from these clips", media=[clips[0]["id"], "D:/shots/intro.mp4"], session_dir="D:/my_plugin/sessions/trailer-12", title="Trailer 12") as job:
    for event in job.events():
        if event.kind == "progress":
            print(event.data.status, event.data.progress)
    result = job.result()
print(result.status, result.text, [output["path"] for output in result.outputs])

# Later, even after a restart: the conversation continues where it stopped.
with self.deepy.run("Make it 6 s", session_dir="D:/my_plugin/sessions/trailer-12") as job:
    result = job.result()
```

**How a job runs.** Deepy has one conversation at a time, so by default a job waits until Deepy and the generation queue are idle and earlier Plugin jobs have finished. Deepy shows the Plugin's conversation while it runs and restores the user's conversation afterwards, even when saved sessions are disabled. The user can follow and stop the job. Changing conversations must wait until the job ends. Do not wait for a job inside a Deepy tool because the job would wait for that tool's request to finish.

The job keeps its assigned workspace for all references, tool outputs and generations. Users can keep their gallery open or switch workspaces throughout the job. Opening the job's workspace shows its live results. Switching away leaves subsequent results there. Use the `workspace_id` from the `started` event to read the job's gallery.

**Listing media.** `self.deepy.gallery(workspace=None, kind=None)` lists the media of a workspace, the one shown by default: dictionaries with `id`, `path`, `kind` (`image`, `video`, `audio` or `3d`), `name`, `selected` and `workspace`. `self.deepy.selected()` is the media selected in the shown gallery (or `None`) and `self.deepy.workspaces()` lists the workspaces with their `id`, `name`, optional `icon`, `storage_mode` and `shown` flag. The `id` is a Gallery media id, the form Deepy tools and MCP agents use (for example `visual:3f2a91c04b7e`). `run()` accepts these ids from any workspace, and also the ids Deepy reports for media of the shown gallery.

**`run(prompt, media=(), *, media_mode="copy", session_dir=None, workspace=None, title=None, instructions=None, shared_memory=False, local_time=False, text_only=False, chat_events=False, on_activity=None, chat_name=None, hold=False, checkpoint=False, checkpoint_interval=2048, rewind=None)`** returns a running `DeepyJob` at once. Check `self.deepy.unavailable_reason` before starting a request to tell the user why Deepy is unavailable. An empty string means Deepy is ready.

*   `prompt`: the request, sent as one message.
*   `media`: Gallery media ids (from any workspace), items returned by `gallery()`, or paths to image, video, audio or 3D files. They are attached to this request only, never to a message the user is writing. A path does not need to be readable by Deepy's own file access: the Plugin imports the file into the job's gallery, as a browser upload does, and Deepy then uses it by its media id.
    To attach a named reference, include `{"path": path, "reference_title": "Alba - original portrait"}` in `media`. Deepy receives its title and Gallery id. A named reference leaves the selection alone.
*   `media_mode`: `"copy"` copies each file into the job's workspace, so the job keeps working if the Plugin deletes its file; media already in the job's gallery (for example the user's selection with `workspace="current"`) are used as they are. `"link"` uses the file where it is, without a copy; the Plugin must keep the file available. Linking needs a workspace with shared storage: it is refused for a workspace that keeps its media in its own folder (temporary workspaces, workspaces of a `session_dir`, and dedicated storage).
*   `workspace`: where Deepy's work goes.
    *   The id of an existing workspace, for example one from `self.deepy.ensure_workspace(...)`: the job works there, and the workspace stays after the job.
    *   `"isolated"` (the default with `session_dir`): a new workspace for this session. It stays in the workspace list, so the user can browse the results later, and the session uses it again when resumed. With `session_dir` its media are stored in `session_dir/gallery`; otherwise it follows the "Default Storage for New Workspaces" setting.
    *   `"temporary"` (the default without `session_dir`): a workspace in a private folder, removed with its files when the job is closed. Outputs stay readable until then: copy the ones to keep.
    *   `"current"` uses the workspace open when the job starts. It keeps receiving the job's outputs even if the user switches away.
*   `session_dir`: a folder holding the conversation (`session.json`, `context.json`, the chat journal) and, with an isolated workspace, its media. An empty or missing folder starts a new session; a folder holding a session resumes it, right after the previous job or days later. The folder must be outside Deepy's sessions folder, and the session belongs to the Deepy version (Zero or Prime) that created it. Deepy displays the Plugin’s live conversation and title in its window. The session stays out of the user's saved history. Without `session_dir`, the job's conversation is discarded when the job is closed.
*   `title`: the session (and isolated workspace) name; by default it is derived from the first request.
*   `chat_name` sets the label beside assistant replies for this conversation. It defaults to the Plugin’s name. Set `deepy_chat_name = "Director"` on the Plugin class for all its jobs or pass `chat_name="Director"` to `run()` for one job. This label leaves the model’s name and persona in `assistant` unchanged.
*   Wrap a series of jobs in `with self.deepy.keep_chat_open(session_dir):` and pass that same `session_dir` to each `run()`. The main Deepy window keeps the latest exchange visible during pauses such as director review or playback. Deepy remains free to handle other requests. A direct user request returns to the user's conversation. The next job in the series shows the Plugin again. Leaving the block releases the display.
*   `text_only=True` starts a writing job in Deepy Prime. The job uses the requested identity and instructions as its system prompt. It has no tool schemas or tool execution. Soulmancer uses a deferred tool in Studio so the director can review the cast and story before a production starts.
*   `instructions`: standing rules for this job, added to Deepy Prime's system prompt while the job runs and removed when it ends; they never reach the user's conversation. Deepy Zero ignores them. Keep them short and the same from one job to the next (a changed text makes Deepy process the session's context again) and put what is specific to the request in `prompt`; a longer method belongs in a Plugin skill they name.
*   `shared_memory`: the notes Deepy Prime keeps across sessions (preferences, recurring characters, corrections); Prime sees the first line of each note and may add, change or delete notes.
    *   `False` (the default): none. The job's session still keeps its own notes, which last through context compaction and are saved with a `session_dir`.
    *   `True`: the user's shared memory, when the user has enabled Shared Memory in Deepy's settings (none otherwise). Use it when the user's own preferences matter to the job.
    *   A folder path: your Plugin's own memory, used whatever that setting, so that its sessions share what Deepy learns without mixing it with the user's notes, for example one folder per production or per character. The folder is created if missing; your Plugin keeps it and decides when to delete it. Notes are Markdown files in it, one topic each with a one-line summary on its first line, so your Plugin can also write notes there for Deepy to find.
*   `local_time`: whether Deepy Prime is told the date and time, as in the user's own chat: at the start, when the conversation resumes, and again when the last time given is an hour old.
    *   `False` (the default): never. Keep it when your Plugin already writes the time in its own prompts, as Soulmancer does, or when the time does not matter.
    *   `True`: this PC's time.
    *   A time zone name such as `"Europe/Paris"`: the time there.
*   `generation_skill=True` moves Prime's media generation guidance and defaults into a skill read with `mcp_resource(uri="wangp://skills/media-generation")`. The skill includes the permitted definitions for `wangp_models`, `wangp_model`, `wangp_templates`, `wangp_validate`, `wangp_generate` and `wangp_postprocess`. Local Prime omits those definitions from its initial prompt. Reading the skill leaves the system checkpoint unchanged. Remote engines keep the tool declarations required for native calls. The default is `False`.
*   `plugin_toolboxes=False` removes the shared `wangp_plugins` tool and its directory for this job. Your Plugin's private Prime tools remain available. The default is `True`.
*   `engine` optionally selects a local Deepy Prime runtime for this job. Pass a `LocalEngine` from `shared.deepy.config`, for example `LocalEngine("qwen38_27b", "gguf_ptq1_25", 32000, "mtp")`. The plugin session uses that model, quantization, context length and speculative method. It summarizes without thinking. Pass `q4_kv_cache=True` to `LocalEngine` to request four-bit keys and values while preserving the user's Q4 variant and exact-token window. The default `engine=None` follows WanGP Configuration. Jobs do not save overrides in server settings. The next caller loads its own runtime if needed.
*   `yield_on_request=True` allows a held job to give Deepy back between turns when a chat request or another plugin needs it. A plugin tool that waits for user input within a turn should check `job.yield_requested.is_set()` periodically, cancel its own job and exit the wait when requested. A later `run()` on the same `session_dir` can continue the conversation.

**Asking about a picture.** Deepy looks at pictures through its visual inspector, and writes the question for the inspector itself. When you need a precise answer, such as the positions of objects, that question can lose a detail of your request: asked only for a description, the inspector gives no coordinates, and Deepy may then estimate positions it never saw. To avoid this, write the inspector's question yourself and ask Deepy Prime to pass it on word for word:

```python
ASK_INSPECTOR = (
    "The request holds a question between <question> and </question>, meant for the visual inspector, not for you. "
    "Call inspect_media once, with all the attached pictures in their order (media_ids), and that text as its question, "
    "word for word: do not shorten, reword, translate or add to it. Then reply with the inspector's answer, unchanged "
    "and complete, and nothing else. Do not call any other tool."
)
question = (
    "List every piece of furniture in this picture as JSON alone, like this: "
    '{"items": [{"what": "chair", "box": [120, 400, 180, 470]}]}. '
    "box is [left, top, right, bottom] in thousandths of the picture's width and height."
)
with self.deepy.run(f"<question>\n{question}\n</question>", media=["D:/shots/room.png"], instructions=ASK_INSPECTOR, thinking=False) as job:
    result = job.result()
print(result.status, result.reply)
```

*   Say exactly which format you want, and ask for positions in thousandths of the picture (0 to 1000): they do not depend on its size. The reply may put the JSON in a Markdown code block, so remove the fences before you read it.
*   Check the reply before you use it. The inspector can still miss or misname things, above all small or unlabelled ones. For a large, detailed picture, send enlarged parts of it, one job for each part. One question can cover up to 8 pictures.
*   `thinking=False` makes such a job a little faster, as Deepy only passes the question on.
*   Keep the usual kind of request when Deepy has to reason about what it sees, for example to compare several pictures and plan a scene from them.

**Rewinding a Deepy conversation.** With `hold=True`, wait for the job's `turn` event before calling `mark = job.checkpoint()` or `job.rewind(mark)`. Rewind restores the conversation and chat immediately. The next `job.steer(text)` resumes from that point. To keep a mark across jobs, use the same plugin, `session_dir` and engine configuration.

For a saved job, `on_prompt_checkpoint=callback` hands the callback a mark just before Deepy generates its first reply. A held job also reports subsequent prompts inside a turn, after complete batches of tools return. This lets a plugin that listens through a tool save each interaction without ending the turn. Keep the callback short. It runs on the inference thread. Store the handle or call `mark.release()`.

Local engines close an open reply as interrupted and apply the next request as steering. Remote engines start a fresh provider conversation on rewind and send the retained history once. A remote mark has `token_count == 0` because Deepy stores message boundaries and has no access to the provider's KV cache. The plugin decides which effects of a batch to keep. For example, Soulmancer restores the prompt before a batch of lines and supplies the part the viewer actually heard. It never restores half of a tool call.

```python
with self.deepy.run("Plan a short play.", session_dir=folder, checkpoint=True) as job:
    result = job.result()
    if result.status != "done":
        raise RuntimeError(result.error or result.status)
    plan = job.final_checkpoint

endings = {}
try:
    for ending in ("a reunion", "a disappearance"):
        with self.deepy.run(f"Give the play {ending}.", session_dir=folder, rewind=plan) as job:
            endings[ending] = job.result().reply
finally:
    plan.release()
```

Marks live in RAM until released or dropped. They survive context compaction and cache eviction within this process. They do not undo tool effects, gallery files or memory notes. A mark may be reused, and `release()` is idempotent. Only request marks you need.

On local engines the first mark can retain the recurrent state already saved in RAM. Later marks share that state until at least `checkpoint_interval` new tokens have accumulated (default 2,048). Set the interval on `run()` to a smaller positive token count for frequent rewinds or a larger one to save RAM. Each mark keeps its exact token offset. Deepy uses the nearest retained prefix and chunk-prefills the remaining tokens. If compaction replaces the prefix, marks share a single copy of the old prompt token IDs. Deepy prefills up to the requested offset when needed. Changing the system instructions can require rendering the conversation again.

**Plugin actions in a writing job.** Pass `deferred_tools=("wangp_plugins:my_plugin:prepare",)` to
allow a single toolbox action. The action keeps its declared GPU policy. Use `ctx.call("wangp_generate",
{"settings": settings})` inside the action to render through Deepy with a separate chat card for each
generation. `shared.mcp.plugin_toolbox.media_entries(result)` returns the generated media in order.
Resolve an entry's path with `ctx.resolve(entry["path"])`. Return `{"status":"done","end_turn":true}`
when the action completes the turn.

**Deferred tools.** A Prime job can pass `deferred_tools=("my_queue", "my_finish")` for a turn that
only queues work. Prime exposes those tools and uses the job's own system instructions. Registered
plugin tools in this list run with Deepy still on the GPU. Use only fast handlers that record requests
for later execution. Return `{"status":"done","end_turn":true}` from the last handler to complete the turn
after the batch. The next request in the same `session_dir` retains the tool calls and results.
Pass changing state as a JSON-compatible dictionary in `turn_state`. The current request carries it
in WanGP's runtime update. The window shows the original request and the standing system prompt
can stay stable for context reuse.

**Tools adapted to a job.** `tool_overrides` changes how a Prime job sees your plugin's own tools, for that job only.
`tool_overrides={"my_say": {"description": "Say a line.", "parameters": ("text",), "pause_reason": "light_job"}, "my_show": None}`
gives `my_say` a shorter description and only its `text` argument, and hides `my_show`. Each key is optional. Use it when a mode
of your plugin needs fewer instructions: Deepy reads less before it answers. The arguments you leave out keep their defaults.

**Activity callbacks.** Pass `on_activity=callback` to receive each lifecycle, status, stats, tool and progress
`SessionEvent` as it happens. These events also remain in the job's event queue. A `wangp_generate` tool
event includes `task`, the template family when known. A status may include `progress`. For a live chat
window, pass `chat_events=callback` to receive chat update dictionaries directly instead of queuing them.
Both callbacks run on the producing thread. Keep them brief and avoid waiting for the job there.

**Following a job.** `job.events(timeout=None)` yields `SessionEvent(kind, data)` objects until the job ends:

| Kind | Data |
| --- | --- |
| `queued` | `None`: the job waits for Deepy to be idle. |
| `started` | `{"session_dir", "workspace_id"}` identifies the job's session and assigned workspace. |
| `status` | `{"kind", "text"}`: Deepy's status line (starting, thinking, paused...). |
| `text` | `{"text", "delta", "last"}`: all Deepy said so far, what was added, and its last message alone. |
| `thought` | `{"id", "text", "delta", "streaming"}` while Deepy thinks, when its model does: one `id` per thought, the thought so far, what was added, and whether it is still being written. Up to three updates per second. |
| `stats` | The line Deepy's chat shows, as `{"text"}`, with the numbers behind it. With a local model: `avg_prefill_tokens_per_second`, `avg_generated_tokens_per_second`, `consumed_tokens`, `max_tokens`, and `prefilling_tokens` while it reads that many tokens before writing. Up to three updates per second. |
| `tool` | `{"id", "name", "label", "status", "status_text"}` when a Deepy action starts or changes state (`running`, `done`, `error`, `interrupted`); a failed action adds `"error"`, its reason. |
| `progress` | A `ProgressUpdate` (`phase`, `status`, `progress` in percent, `current_step`, `total_steps`, `unit`) for generations run by the job. |
| `output` | `{"id", "path", "kind", "name", "label"}` for each media file Deepy writes. |
| `chat` | Pass `chat_events=True` to `run()` to receive updates from the first message for the Deepy window in your page. |
| `done`, `cancelled`, `error` | The `DeepyResult`; always the last event. |

`job.result(timeout=None)` waits for the `DeepyResult`: `status` (`"done"`, `"cancelled"` or `"error"`), `text` (all Deepy said during the job), `reply` (its last message alone), `outputs` (as in `output` events), `session_dir` and `error`. The job ends once the user's conversation has been brought back. `job.cancel()` stops a job that is waiting, or interrupts Deepy's work on it; a stop from the Deepy chat ends the job as `cancelled` too. `job.close()` (or leaving a `with` block) cancels a job still running and deletes its private files, temporary workspace included.

**Updating a named reference.** Call `job.update_reference(path, title)` to add or refresh an image during a job. In a dedicated workspace the file must already be in its media folder. Replace the contents at the same path to retain the Gallery id. The method returns the media id, title and type while the job owns the workspace, or `None` if it no longer owns it. Pass the updated reference to Deepy in the next tool result if it needs to know what changed.

**Steering a running job.** `job.steer(text)` sends Deepy a message while it works on the job; Deepy applies it at its next step, as a message typed in the Deepy chat while it works. The reply and media that follow belong to the job's result. It raises an error once the job has ended: send the message with a new `run()` on the same `session_dir`.

For a held job that takes input through a listening tool, try `job.steer_thinking(text, grace_seconds=0)` before putting a new message in the tool's inbox. A `True` result means Deepy accepted the whole prompt and will stop the current response. A positive grace period gives the current thought up to that many seconds to finish. A `False` result leaves delivery to the caller, for instance when a tool is already listening or another message is pending. The method leaves running tools alone.

**Pausing and resuming.** A job kept in a `session_dir` can be stopped with `job.cancel()` and continued later, even after WanGP restarts: a new `run()` on the same `session_dir` finds the conversation again, so the request only needs to say what to finish. To leave the GPU free meanwhile, `self.deepy.release_vram(timeout=120)` takes Deepy's model out of VRAM once Deepy is idle (it returns `False` if Deepy is still busy after `timeout` seconds); the model comes back at Deepy's next request.

**Starting a conversation again.** `self.deepy.forget_session(session_dir, keep_in=None)` forgets the conversation kept in `session_dir`, with its notes and the context Deepy keeps ready for it: the next `run()` there starts a new one. The folder moves to `keep_in`, a folder on the same drive that does not exist yet, or is deleted without it; the call returns where it moved. It raises an error while a job runs or waits in that session, or while another WanGP uses it. It also refuses a session whose isolated workspace keeps its media in `session_dir/gallery`: run conversations you want to start again in a workspace of your own (`ensure_workspace`), whose media stay where they are.

**Workspaces of your own.** `self.deepy.ensure_workspace(name, folder, icon=None)` returns the id of the workspace that keeps its media in `folder`, created with `name` the first time and never archived for inactivity. Pass `create=False` to update an existing workspace at startup without creating a gallery. The method returns `None` if the folder has no workspace. A Plugin can keep a project's media in its own folder and pass the id as `workspace` to `run()`. `self.deepy.deepy_type` is the Deepy version jobs run with (`"zero"` or `"prime"`).

Set `deepy_workspace_icon = "🎬"` on your `WAN2GPPlugin` subclass to identify its folder, isolated and temporary workspaces. `ensure_workspace` accepts a single emoji in `icon` to override that default for a folder, including an existing one. An empty string restores the standard workspace icon. Running a job in `current` or by workspace id leaves that workspace’s icon unchanged. The picker highlights the active icon automatically. Browsers without styled dropdowns show **Live** instead.

For custom artwork, pass `picker_svg` (SVG text) alongside `icon` in `register_workspace_provider`. Styled dropdowns show the artwork for that default emoji. Native dropdowns keep the emoji. A plugin that changed names can pass `legacy_icon(folder, icon)`, a fast predicate that recognizes its old dedicated folders and their previous default icon. This only changes how the picker displays those folders. It leaves ownership, files and saved icons untouched.

**Workspace manager integration.** In `setup_ui()`, call `self.register_workspace_provider(owns_folder, prepare_delete, group="default", label=self.name)` for each category of project galleries. Use a distinct stable group key per category. Pass an optional `icon="👤"` to distinguish a category in both pickers. This replaces the shared plugin icon on existing galleries and keeps other custom icons. The manager lists all workspaces in the category, while the main gallery shows its current or latest session. The plugin supplies both callbacks.

* `owns_folder(folder)` receives an absolute `Path`. Match only the app's project media folders under its configured root. Keep this check inexpensive. It also identifies existing galleries at startup. Display names and emoji can change.
* `prepare_delete(folder)` returns a tuple of warning text, stable JSON-serializable target IDs and a no-argument deletion callback. The warning should name the affected sessions, productions and media. Both the preview and confirmation call this function. Leave data unchanged until WanGP invokes the callback. WanGP checks the IDs and warning again, blocks live workspaces and removes the workspace only after the callback succeeds. Check app activity and target ownership again in the callback and raise `ValueError` with a user-facing message to cancel. A project already removed from the app can return an empty list of IDs and `None` for the callback.

An optional `legacy_title=...` callback receives `(folder, name)` at startup. Return a replacement only for a recognizable old automatic name. Return `None` to keep the current name. WanGP skips galleries marked as renamed by the user. For projects whose title changes, `ensure_workspace(name, folder, rename=True)` updates the automatic label while preserving user renames.

**Deepy History.** To show saved Prime conversations under the same workspace filter, pass `history_sessions=self.history_sessions` to `register_workspace_provider`. The callback receives a tuple of owned gallery folders. Yield zero or more `WorkspaceSession` entries per folder. A gallery may serve several conversations. The browser asks for one gallery again when opening an item, so return only current entries for the supplied folders.

The History filter uses the provider's workspace icon and picker artwork. Each session shows its gallery's icon, including any custom emoji the user chose.

```python
from shared.utils.plugins import WorkspaceSession

def history_sessions(self, folders):
    for folder in folders:
        project = folder.parent
        yield WorkspaceSession(folder, project / "session", "#/project/" + project.name,
                               documents=project / "documents")
```

Use absolute paths. The second argument is the Deepy `session_dir`. The optional fragment opens that project in your registered web app. Use `title=` to override the saved title and `documents=` to include a project folder intended for the user in **Files**. Keep the callback read only and inexpensive. Deepy reads saved snapshots without starting a job. History permits copying items out. The plugin retains control over resuming, renaming and deleting its sessions.

When deletion starts inside your app, wrap the deletion of the last session using a gallery in `deleting_workspace`. The context checks for active work before deletion and removes the gallery entry on success. Raise an exception if deletion fails. Keep this wrapper out of the callback returned by `prepare_delete`, where WanGP already manages the entry.

```python
from shared.deepy.plugin_jobs import deleting_workspace

with deleting_workspace(project_media_folder):
    store.trash(project_id)
```

**Generating without Deepy.** `self.deepy.web_session(workspace=None)` returns a `WanGPSession` whose `submit_task(settings, callbacks=None)` adds tasks to the web UI's queue from any thread, for example from a Plugin web app. With a workspace id, its generations record in that workspace without changing the gallery the user is viewing.

#### Required generation models

Pass `required_models` to `self.deepy.run()` when your app has already chosen the models a job needs.
Use exact WanGP `model_type` IDs from your app's settings. A private template can supply its ID directly.
For Deepy templates, `template_models` resolves a task's configured default or a named `task/name` variant.

```python
from shared.deepy.model_downloads import template_models

models = template_models("edit_image", "gen_video_with_refs")
models.add(my_preset["model_type"])
with self.deepy.run(prompt, required_models=models) as job:
    result = job.result()
```

While online, Deepy can discover and download those models even under **No Downloads**. All other
choices follow [Allow Model Downloads](DEEPY.md#allow-model-downloads). Only declare models your
app requires. Keep this list in plugin code and never populate it from an assistant's tool arguments.
The list is fixed when the job starts. Pass it again when resuming a saved conversation.

For direct generation, use the same argument on a web session. Pass the expanded settings for a private preset.

```python
session = self.deepy.web_session(workspace, required_models=[my_preset["model_type"]])
job = session.submit_task(my_preset)
```

The exception lasts for that session. Pass `required_models=[]` to apply Deepy's policy without
exceptions. Omitting the argument on `web_session()` keeps ordinary web queue behavior.
Declaring models starts no downloads. WanGP checks disk space when a generation needs files.
**Offline mode always wins.** Installed models still work and missing files stay blocked.

### Sharing SAM 3.1 masks

Use `preprocessing.sam3.masks` for the same SAM 3.1 predictor as Magic Mask, Mask Generator and WanDini. Request the assets before taking the GPU, then run inference inside the plugin's GPU turn. For example, given an RGB NumPy frame and a job with cancellation support, a plugin can request separate keyword instances and a click mask.

```python
from preprocessing.sam3 import masks
from preprocessing.sam3.assets import query_download_def
from shared.utils.download import process_files_def_if_needed

process_files_def_if_needed(query_download_def(), gen={"abort_callback": job.stop.is_set})

# Inside the plugin's GPU turn
prompts = [
    masks.keyword_prompt(0, "person"),
    masks.relative_point_prompt(0, [(0.4, 0.6)], [1]),
]
people, click = masks.preview(frame, prompts, progress=lambda *_: job.check())
instances = people["out_binary_masks"]
selected = masks.preview_mask(frame, click)
```

Coordinates in `relative_point_prompt` range from 0 to 1. Labels 1 and 0 include and exclude points. For video, pass the RGB frames and prompts with zero-based reference frame indices to `masks.track(frames, prompts)`. These calls serialize access, close their sessions and return CPU results. Let WanGP manage the shared `SAM3` entry in the offload registry. Closing a tab should leave it available to other callers.

On CUDA, SAM 3.1 keeps the resized pixels and image features of the last successful preview in RAM (about 13 MiB). Repeated clicks and keywords can reuse them when the frame contents match. Each video job can also keep features for repeated selections, up to 512 MiB or one sixteenth of available RAM, whichever is smaller. A job reuses features only for identical frame ranges and batch sizes. The video cache expires when the job ends. **Unload Models** clears the preview cache.

### Plugin Web Apps

Declare navigation in `plugin_info.json`; the Plugin manager provides the controls, URL routing and return behavior for ordinary Gradio tabs and embedded web apps alike:

```json
{
  "name": "My App",
  "app_url": "/my-app",
  "fullscreen": true,
  "app_tab": "my_tab"
}
```

- `app_url` is an optional short local path, with one lowercase segment. It opens the app's tab, in full screen when supported. WanGP routes and URLs claimed by another plugin are rejected. The existing `url` property remains the repository URL.
- `fullscreen` adds the shared **Full Screen** and **WanGP** return controls. Full screen expands the existing tab in place, preserving form values, iframe state and running event subscriptions. Refreshing its address reopens that tab in full screen.
- `app_tab` selects the tab declared with `add_tab(tab_id=...)`; omit it to use the first declared tab. A Plugin must have a matching tab. Other tabs retain normal navigation.

Both navigation properties are optional and independent. A fullscreen app without `app_url` uses `/plugins/<folder_id>/`. Only enabled, loaded plugins register their routes. Folder URLs keep their address and open the requested app without showing another tab first, behind WanGP's existing authentication. Returning with **WanGP** shows the same app in the main interface at WanGP's root address. Ordinary tab switching keeps this root address; only fullscreen or opening a folder link uses the app's folder URL. Use the shared controls rather than creating a separate return link to the WanGP root.

A Plugin can also serve its own page when its interface does not fit Gradio components. In `setup_ui`:

```python
self.register_web_app("/my_plugin", self.create_web_app)

def create_web_app(self):
    from fastapi import FastAPI
    app = FastAPI()

    @app.get("/")
    def index():
        return {"hello": "world"}

    return app
```

`register_web_app(path, factory)` serves `factory()`, an ASGI application such as a FastAPI app, at `path` from the WanGP server, behind its authentication. The factory runs once when the server starts, after WanGP's globals have been injected. If `app_url` uses that same path, embed the web page with `<iframe src="./my_plugin/?embedded=1">`; the embedded request reaches the web page while the public URL opens its WanGP tab. API and asset subpaths continue to reach the web app. Use relative URLs in the page so that it works wherever it is mounted. Wrap a full-height iframe in `<div class="wangp-addon-web-view">` to fit it to the shared fullscreen view. The bundled Showrunner Plugin is an example; Media Flow uses ordinary Gradio components and needs only the JSON declarations. Web apps without these declarations retain their existing independent URLs.

A web page in an iframe can carry the Full Screen control in its own header, which saves the bar above the page. Each time the page draws its header, it calls `window.parent.WanGPAddonNavigation?.headerButton(window.frameElement, header, className)`: the header gets a button that opens Full Screen from the tab and goes back to WanGP from full screen, with its tooltip, and the bar goes away. `className` is optional and styles the button as the page's own. Pages that do not call it keep the bar.

#### Deepy's Window in Your Page

Soulmancer and Showrunner use the shared read-only chat component. Put `<!-- DEEPY CHAT -->` before
your app script and serve the page with `shared.deepy.chat.embed_plugin_chat(page)`. The plugin's
authenticated history endpoint should call `shared.deepy.plugin_jobs.read_chat_updates(session_dir,
after, download_roots=[production_folder])` for the selected production. Only include folders whose
media belongs to the plugin. Forward the job's original `chat` payloads to the window.

```javascript
const chat = window.mountDeepyChat(root, {
  read: after => api.conversation(productionId, after),
  onMedia: mediaPopup,
  compact: false,
});
chat.visible(true); // false when the tab closes
// On each chat event call chat.live(event.data).
// Call chat.finished() at the end of the job and chat.catchUp() after reconnecting.
```

The shared component opens Deepy's own iframe on first use, handles saved replay and live updates,
and preserves scroll position. Set `compact` to false to open the tool groups by default.
To embed an interactive window directly, use the lower-level iframe API.

```html
<iframe src="../deepy/window?contour=0&input=0&avatars=0&wide=1"></iframe>
```

| Option | Effect |
| --- | --- |
| `contour=0` | No border around the window. |
| `input=0` | No text input: the window only shows the conversation. |
| `stats=0` | No line of speeds under the conversation. |
| `avatars=0` | No name beside the messages. |
| `stop=0` | No Pause and Stop on the status line. |
| `actions=0` | No buttons on the messages. |
| `actions=copy` | Show only Copy request on user messages. Set `copyRequests: true` in `mountDeepyChat` for this option. |
| `compact=0` | Every step shown, instead of grouped under each answer. |
| `wide=1` | Messages use the whole width, for a narrow panel. |
| `font=0.84` | Text size. |
| `theme=dark` | Dark colors, also with `DeepyWindow.theme("dark")`. |

Once the iframe has loaded, your page drives it through `frame.contentWindow.DeepyWindow`:

- `replay(events)` displays the current conversation. Call `shared.deepy.plugin_jobs.read_chat_updates(session_dir, after=0)` for the live turn when that session is running or its saved messages otherwise. Pass the returned `next` as `after` on the next read. A true `restart` means the conversation was rewound.
- `update(data)` applies one `chat` event of a running job.
- `reset()` empties the window, `rejoin()` comes before `update` again after your page skipped some, and `shown()` puts the reader back in place when the iframe returns from being hidden.
- `onGap` is called when an update could not be placed: read the saved conversation again. `onSubmit(text)` receives what the user typed in its input.

### Working with Showrunner

A Plugin can offer its own methods to the others: it overrides `plugin_api(self, plugin)` and returns an object, `plugin` being the one that asks. The others reach it with `self.app_api("<folder_id>")`, which returns `None` when that App or Plugin is disabled or offers nothing. Ask from `post_ui_setup` on, in your callbacks, your web app or your Deepy actions, but not in `setup_ui`: some Plugins are not loaded yet at that point.

Showrunner offers such an API: your Plugin can read its productions, send pictures to them, and add a button to its cast cards. It needs a WanGP version newer than 24.01. For example, a Plugin that builds sets and renders views of them:

```python
def setup_ui(self):
    self.register_web_app("/my_sets", self.create_web_app)

def post_ui_setup(self, components):
    if showrunner := self.app_api("showrunner"):
        showrunner.add_card_button("Open in My Sets", "/my_sets/?production={production}&card={card}", cards="places")
    return {}

def send_view(self, production, card, picture):  # called by a button of the Plugin's page
    self.app_api("showrunner").send_picture(production, picture, card=card)
```

Showrunner's page shows the button only while your Plugin is enabled. It opens your page in a new browser tab, with the ids of the production and of the card.

| Call | What it does |
| --- | --- |
| `add_card_button(label, url, *, cards="all", title="")` | Adds a button to the cast cards. `url` is a page your Plugin serves with `register_web_app`; `{production}` and `{card}` in it become the ids. `cards` is `"places"`, `"others"` (people and things) or `"all"`. `title` is the tooltip. The same label again replaces the button. |
| `productions()` | The user's productions, without the archived ones: a list of `id`, `title`, `kind` and `updated`. |
| `production(id)` | One production as it is now (see below). |
| `send_picture(production, picture, *, card=None, shot=None, at="start", main=False)` | Copies a picture file into the production, for a card or for a shot. Your file stays where it is. |

`production(id)` returns `id`, `title`, `kind`, `size` (the size its pictures are made at, such as `"1280x720"`), and:

- `cast`, its cards: `id`, `name`, `role`, `place` (`True` for a place), `description`, `picture` (the one its shots use), `pictures` (all of them) and `locked`.
- `shots`, in the order of the edit: `id`, `title`, `description`, `cast` (the ids of its cards), `duration_s`, `start_picture`, `end_picture`, `take` (the file of the chosen take, a video or a picture) and `locked`.

Files are absolute paths, or `None`. Read them, but do not change or delete them: they belong to the production. Later versions can add fields, so ignore the ones you do not know.

`send_picture` works in two ways:

- **To a card** (`card=`): the picture joins the card's pictures. A card's first picture is the one its shots use; pass `main=True` to use a later one instead. A card gives its shots one picture: for another side of the same set, use a second card.
- **To a shot** (`shot=`): the shot starts on the picture, or ends on it with `at="end"`. It replaces the picture the shot had there. Not every video model can end on a picture: if the shot's model cannot, Showrunner says so when the shot is rendered.

The user sees the change at once on an open page and can undo it. Showrunner treats it as the user's own change, so send a picture when they ask for it, not by yourself. Calls that cannot be done raise a `ValueError` whose message you can show, for example when the user locked the card or the shot. A missing or unreadable file raises an `OSError`.

If your `app_url` is the same path as your web app, add `embedded=1` to the button's address (`/my_sets/?embedded=1&production={production}&card={card}`): without it, the address opens your tab in WanGP.

A Deepy action of your Plugin can also be called by the showrunner while it works. Such an action must not start its own Deepy job with `self.deepy.run()`: that job would wait for the showrunner's to end. Call WanGP's tools with `ctx.call` instead (see [Plugin toolboxes for agents](#plugin-toolboxes-for-agents)).

## Examples

### Example 1: Creating a New Tab

**File Structure:**
```
plugins/
└── greeter_plugin/
    ├── __init__.py
    └── plugin.py
```

**Code:**
```python
# in plugins/greeter_plugin/plugin.py
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin

class GreeterPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Greeter Plugin"
        self.version = "1.0.0"
        self.description = "Adds a simple 'Greeter' tab."

    def setup_ui(self):
        self.add_tab(
            tab_id="greeter_tab",
            label="Greeter",
            component_constructor=self.create_greeter_ui,
            position=2 # Place it as the 3rd tab (0-indexed)
        )
        
    def create_greeter_ui(self):
        with gr.Blocks() as demo:
            gr.Markdown("## A Simple Greeter")
            with gr.Row():
                name_input = gr.Textbox(label="Enter your name")
                output_text = gr.Textbox(label="Output")
            greet_btn = gr.Button("Greet")
            
            greet_btn.click(
                fn=lambda name: f"Hello, {name}!",
                inputs=[name_input],
                outputs=output_text
            )
        return demo
```

### Example 2: Injecting UI Elements

This example adds a simple HTML element right after the "Loras Multipliers" textbox.

**File Structure:**
```
plugins/
└── injector_plugin/
    ├── __init__.py
    └── plugin.py
```

**Code:**
```python
# in plugins/injector_plugin/plugin.py
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin

class InjectorPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "UI Injector"
        self.version = "1.0.0"
        self.description = "Injects a message into the main UI."

    def post_ui_setup(self, components: dict):
        def create_inserted_component():
            return gr.HTML(value="<div style='padding: 10px; color: gray; text-align: center;'>--- Injected by a Plugin! ---</div>")

        self.insert_after(
            target_component_id="loras_multipliers",
            new_component_constructor=create_inserted_component
        )
```

### Example 3: Advanced UI Injection and Interaction

This Plugin injects a button that interacts with other components on the page.

**File Structure:**
```
plugins/
└── advanced_ui_plugin/
    ├── __init__.py
    └── plugin.py
```

**Code:**
```python
# in plugins/advanced_ui_plugin/plugin.py
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin

class AdvancedUIPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "LoRA Helper"
        self.description = "Adds a button to copy selected LoRAs."
        
    def setup_ui(self):
        # Request access to the components we want to read from and write to.
        self.request_component("loras_multipliers")
        self.request_component("loras_choices")

    def post_ui_setup(self, components: dict):
        # This function will create our new UI and wire its events.
        def create_and_wire_advanced_ui():
            with gr.Accordion("LoRA Helper Panel (Plugin)", open=False):
                copy_btn = gr.Button("Copy selected LoRA names to Multipliers")

            # Define the function for the button's click event.
            def copy_lora_names(selected_loras):
                return " ".join(selected_loras)

            # Wire the event. We can access the components as attributes of `self`.
            copy_btn.click(
                fn=copy_lora_names,
                inputs=[self.loras_choices],
                outputs=[self.loras_multipliers]
            )
            return panel # Return the top-level component to be inserted.

        # Tell the manager to insert our UI after the 'loras_multipliers' textbox.
        self.insert_after(
            target_component_id="loras_multipliers",
            new_component_constructor=create_and_wire_advanced_ui
        )
```

### Example 4: Accessing Global Functions and Variables

**File Structure:**
```
plugins/
└── global_access_plugin/
    ├── __init__.py
    └── plugin.py
```

**Code:**
```python
# in plugins/global_access_plugin/plugin.py
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin

class GlobalAccessPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Global Access Plugin"
        self.description = "Demonstrates reading and writing global state."

    def setup_ui(self):
        # Request read access to globals
        self.request_global("server_config")
        self.request_global("get_video_info")
        
        # Add a tab to host our UI
        self.add_tab("global_access_tab", "Global Access", self.create_ui)
        
    def create_ui(self):
        with gr.Blocks() as demo:
            gr.Markdown("### Read Globals")
            video_input = gr.Video(label="Upload a video to analyze")
            info_output = gr.JSON(label="Video Info")
            
            def analyze_video(video_path):
                if not video_path: return "Upload a video."
                # Access globals as attributes of `self`
                save_path = self.server_config.get("save_path", "outputs")
                fps, w, h, frames = self.get_video_info(video_path)
                return {"save_path": save_path, "fps": fps, "dimensions": f"{w}x{h}"}

            analyze_btn = gr.Button("Analyze Video")
            analyze_btn.click(fn=analyze_video, inputs=[video_input], outputs=[info_output])

            gr.Markdown("--- \n ### Write Globals")
            theme_changer = gr.Dropdown(choices=["default", "gradio"], label="Change UI Theme (Requires Restart)")
            save_theme_btn = gr.Button("Save Theme Change")

            def save_theme(theme_choice):
                # Use the safe `set_global` method
                self.set_global("UI_theme", theme_choice)
                gr.Info(f"Theme set to '{theme_choice}'. Restart required.")

            save_theme_btn.click(fn=save_theme, inputs=[theme_changer])

        return demo
```

### Example 5: Using Helper Modules (Relative Imports)
This example shows how to organize your code into multiple files within your Plugin package.

**File Structure:**
```
plugins/
└── helper_plugin/
    ├── __init__.py
    ├── plugin.py
    └── helpers.py
```

**Code:**
```python
# in plugins/helper_plugin/helpers.py
def format_greeting(name: str) -> str:
    """A helper function in a separate file."""
    if not name:
        return "Hello, mystery person!"
    return f"A very special hello to {name.upper()}!"

# in plugins/helper_plugin/plugin.py
import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from .helpers import format_greeting # <-- Relative import works!

class HelperPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Helper Module Example"
        self.description = "Shows how to use relative imports."

    def setup_ui(self):
        self.add_tab("helper_tab", "Helper Example", self.create_ui)

    def create_ui(self):
        with gr.Blocks() as demo:
            name_input = gr.Textbox(label="Name")
            output = gr.Textbox(label="Formatted Greeting")
            btn = gr.Button("Greet with Helper")
            
            btn.click(fn=format_greeting, inputs=[name_input], outputs=[output])
        return demo
```

### Example 6: Extending Deepy Prime and Deepy Zero

This extension exposes one implementation to both Deepy runtimes. Prime receives a normal MCP function; Zero receives its classic native equivalent.

```python
# in plugins/preset_lookup/plugin.py
from shared.utils.plugins import WAN2GPPlugin


class PresetLookupPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "Preset Lookup"
        self.description = "Lets Deepy search this Plugin's presets."

    def setup_ui(self):
        self.register_deepy_prime_tool(
            self.search_presets,
            name="preset_lookup",
            display_name="Search Plugin Presets",
            pause_runtime=False,
        )
        self.register_deepy_zero_tool(
            self.search_presets,
            name="preset_lookup",
            display_name="Search Plugin Presets",
            parameters={
                "query": {"description": "Words to match in preset names and descriptions."},
                "limit": {"description": "Maximum results to return.", "minimum": 1, "maximum": 20},
            },
            pause_runtime=False,
        )

    def search_presets(self, query: str, limit: int = 5) -> dict:
        """Search the Plugin preset catalog and return the best matches."""
        matches = self._search_catalog(query)[:limit]
        return {"status": "done", "matches": matches}

    def _search_catalog(self, query: str) -> list[dict]:
        # Replace with the Plugin's real lookup implementation.
        return [{"name": "Example", "description": query}]
```

## Finding Component IDs

To interact with an existing component using `request_component` or `insert_after`, you need its `elem_id`. You can find these IDs by:

1.  **Inspecting the Source Code**: Look through `wgp.py` for Gradio components defined with an `elem_id`.
2.  **Browser Developer Tools**: Run Wan2GP, open your browser's developer tools (F12), and use the "Inspect Element" tool to find the `id` of the HTML element you want to target.

Some common `elem_id`s include:
*   `loras_multipliers`
*   `loras_choices`
*   `main_tabs`
*   `gallery`
*   `family_list`, `model_base_types_list`, `model_list`

---

> Applies to: Installing and developing WanGP Plugins. Registration and handler examples are Python code; exposed tools depend on the Plugins enabled in the installation.
