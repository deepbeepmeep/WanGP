<!-- Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
# WanDini

Open **WanDini** in WanGP or visit `/wandini/` on your WanGP server. Choose **Keep It** on the first-visit card. If you removed it, enable WanDini in the Apps manager. Choose **Try the layered sample** for an editable poster, or open a photo, paste an image, or pick a picture from the current gallery.

## Choose the terminology

Open **WanDini settings → Terminology**. **Auto** follows WanGP’s **Christmas Decorations** setting, which defaults to December. The hint tells you which labels are active. Choose **Magic** or **Classic** and press **Save** to use the same labels all year. WanDini remembers your choice in this browser.

| Magic | Classic | What it does |
|---|---|---|
| Wand | Pointer | Pick a subject, move it or turn it. |
| Spell | Instruction | Tell Deepy what you want to change. |
| Spellbook | Saved instructions | Reuse an instruction on any image. |
| Cast · Execute on draft | Execute on draft | Let Deepy edit and check a draft. You decide whether to keep it. |

## Work on several images

Choose **Open images** on the start screen to open files in separate tabs. Use **+** beside the tabs to open another image, a blank canvas or a recent project. Inside an image, **Add** puts files on that canvas as new layers.

Switch tabs while a generation runs. Each image has its own undo history during the editing session. After a restart, WanDini shows the project selector with your tabs restored and the last image first under **Recent projects**. Click a tab or a project to open it. Direct project links open the linked image. The **×** closes a tab and keeps the project available.

- **Duplicate image** copies the entire stack, including hidden layers, masks and 3D poses. The copy has its own workspace and starts with an empty task history.
- **Copy to…** on the object toolbar sends a subject to another image as a new top layer. You can also select a layer, press **Ctrl C**, switch tabs and press **Ctrl V**. Drag the copy to position it. The original stays in place.
- The trash button beside **Duplicate image** asks for confirmation before moving the image, its versions and its workspace media to the trash. Other projects and exports saved elsewhere stay intact. The trash button in the layer panel removes only the selected layer.

## Pan and zoom

Scroll to zoom around the pointer. To see the rest of the picture, click **Pan** beside the zoom controls and drag. Click **Pan** again or press **H** to return to your tool. For a quick look while painting, hold **Space** and drag, or drag with the middle mouse button. Panning leaves the layers and selection in place. Press **0** or click the zoom percentage to fit the picture again.

## Repair a painted area

1. Select an unlocked picture layer and click **Repair** on the left, or press **B**. A saved selection or a subject picked with SAM gives you a starting mask.
2. Set **Brush size** with the slider or **[** and **]**. Paint over what you want to change. Right-drag to remove parts of the green mask. You can also hold **Alt** or choose **Erase**. **Clear mask** starts over.
3. Leave **Replacement** empty to reconstruct the background. To put something else there, describe it, for example “a yellow tennis ball on the grass.” Leave enough space inside the mask for the whole replacement.
4. Choose **Repair area**. Compare the results, then click **Use repair** or **Cancel**. Cancel returns to the mask. Keeping a repair puts a new picture layer just above the hidden original, with the original transparency and all pixels outside the mask intact.

Repair uses Qwen Image 2.1 Turbo for masked inpainting. The default repair model in settings controls background repair when separating or moving objects. It does not change the brush tool.

## Pick a person or object

In a photo of a robot on a beach, the robot is an **object**. The whole photo starts as one **layer**, shown as a row on the right. Separate the robot and it gets its own row. You can now turn the robot while the beach stays still.

- Use **Pick subject** to click a person or object inside the photo. Drag it to make a new layer and repair the space it leaves.
- Use **Move photo** to move everything in the photo together. These two choices disappear on a separate cutout. Just drag the cutout to move it.

New objects and duplicates start at the top of the stack, in front of existing layers. Drag a row to change the order. Hover over a tool on the left or focus it with the keyboard for a short explanation.

Drag the horizontal divider below the layer list to give more space to the list or to the controls beneath it. You can also focus the divider and press **↑** or **↓**. WanDini remembers the position in this browser. Double-click the divider or press **Enter** to restore the default.

- **One person in a group** — Click their face or clothing. SAM 3.1 first looks for whole people and selects the one under your pointer. Use the counter on the floating toolbar to cycle through individual matches, or **Choose from … objects** to see them together.
- **A specific object** — Click it, or type a short name such as `motorcycle` or `red bag` and press **Enter**. You can also type a name and click a particular match. On an unnamed click outside a detected person, WanDini uses SAM point selection. For a detail on a person, name the detail.
- **One main subject** — Choose **Split scene** to have Ming separate the foreground and generate the background in one pass. Drag the resulting layer as often as you like. Use **Split** in the left toolbar for more than two layers or to describe each part.

To extract several objects, choose **People** or type a name and choose **Find**. You can also use **Select** with a name such as `person`, set **Max objects** from 1 to 32 and choose **Select with SAM 3.1** without adding points.

1. When SAM finds several objects, each starts with a green outline. Click inside an object or on its outline to exclude it. Its outline turns gray. Click again to restore it. **None** lets you start empty and pick just a few. **All** restores the whole set.
2. Check the count above the canvas. Choose **Separate & repair** to put each green object on its own layer. WanGP repairs the combined area once and keeps the gray objects in the photo. **Ctrl Z** undoes the entire separation.
3. For a copy with the original photo still visible, use **Copy as layers** instead. **Use as selection** saves the green areas as a single mask for editing or brushing. **Esc** dismisses the review.

For an individual subject, the green outline follows its shape, including gaps and holes. **Shift-click** to add a missing region or **Alt-click** to subtract one. On touchscreens choose **Include** or **Exclude** in the layer panel, then tap the picture. **Esc** clears the preview.

**Drag** to move the subject or choose **Make layer** to separate it in place. The checkerboard marks the area being rebuilt. You can keep dragging, rotating or resizing the cutout while WanGP works. Canceling a repair leaves the original intact. The result has a hidden original, a repaired background and the movable subject. Further moves use the layers directly. **Ctrl Z** undoes a move.

### Which model fills the gap?

Choose **WanDini settings → Default repair model** and save **Automatic**, **Ming** or **Qwen**. WanGP remembers the choice across restarts for every image in this installation. It applies when moving or removing a subject, separating several objects, or repairing a saved selection. **Reset to Auto** restores Automatic when you save.

The hint above the canvas names the model that will start the repair. To choose another model for just this subject or group, use **Repair** in the right panel before you move or separate it. Moving an object that already has its own layer needs no repair.

- **Qwen Image 2.1 Turbo** fills the gap locally. Automatic uses it when SAM found several matches or the selection covers less than 18% of the source photo. **Separate & repair** uses one pass for all selected objects. Local repairs can leave shadows outside the selection.
- **Ming** rebuilds the entire background and can change other details. Automatic tries it for a single subject covering at least 18% of the source photo. The measurement uses the selected pixels, so zooming or resizing the photo on the canvas makes no difference.
- If Ming separates a different subject, Automatic switches to Qwen. If Ming leaves a blurred patch, Automatic can use Qwen to restore the missing texture. Choosing **Ming** manually disables both automatic follow-ups.

For a preview before keeping the layers, choose **Edit** and then **Lift & repair**. Choose **Check background alone** in the preview.

Drag a **square grip** on the outline to resize. Drag the **curved arrow** to rotate or click it for a quarter turn. Hold Shift to snap rotation to 15° increments. **Edit** opens a prompt for the highlighted area. The copy button duplicates just the subject. The trash button removes it and repairs its old position.

Objects stay selectable beyond the canvas. Drag a dimmed part to move it. If the object is entirely out of view, click its thumbnail beside the zoom controls or choose its row in **Layers**. The view moves to the object without changing its position. **Bring back** centers it on the canvas. **Ctrl Z** undoes that move. Canvas exports include only the area inside the canvas. Sending an object to the gallery includes the entire object.

## Bring a result back to the original picture

**Create** and **Edit** show the finished picture on the canvas. Choose **Add as new layer** to keep a whole generated picture or **Use edited layer** to keep an edit with the old layer hidden. **Cancel** leaves the original alone.

To keep just a character, choose **Copy object to original** above the preview and click the character. For an edit with a selection, the button uses that selection directly. Drag, resize or rotate the cutout on the original scene. Choose **Place object** to keep it as a new layer, or **Cancel** or **Esc** to discard the placement. Copying skips background repair.

If you already kept the picture, use **Pick subject** to click a character in it, then choose **Copy to original**. The full result stays in the stack with its eye turned off. You can also use **Select** and **Select with SAM 3.1** to see a green mask, refine it with the brush and copy the cutout. **Lift & repair** is for moving a subject out of its existing photo.

## Turn a cutout in 3D

1. Click the subject or find it by name. Check the thumbnail.
2. Choose **Textured 3D** on the floating toolbar, pick a Deepy template and confirm **Generate textured 3D**. Auto uses FLiTo native PBR. WanDini finds a starting view that matches the photo. If the project changes while you wait, open **Versions → Task history** to review the model in a copy.
3. Drag to turn and tilt the mesh, or use the sliders. **Front** returns to the starting view. Use **Move** or Shift-drag to reposition the object. Adjust **Size**. For a selection on a flat photo, choose **Prepare background** to rebuild the scene while you turn the model. Otherwise **Place** starts the repair. A previously separated layer already has a background. **Esc** discards the pose preview.
4. Choose **Pose in 3D** on the placed object to turn it again. The project ZIP includes the mesh, source cutout and pose. **GLB** downloads the textured model with the current turn, tilt, canvas rotation and flips. You can save the pose before placing it.

You can switch tools while posing. If you have changed the pose, WanDini asks before discarding it. FLiTo uses the GPU and its experimental native PBR materials can show missing or softened details. The checkpoint is for non-commercial research. **Quick 3D** builds a rounded relief locally and projects the same photograph onto both sides. It works best for modest turns. Both previews require WebGL 2.

## Split an entire image

For a poster with several parts, try **Split** first. With Ming, specify a count or name the parts on separate lines, from the front to the background. With Qwen Image Layered, set the count and optionally describe the picture. The returned parts are raster images. Use **Text** for lettering you can edit later.

**Split** works on the selected row. On an existing cutout it looks for smaller parts and preserves the original colors, transparent edges and holes. You may get fewer parts than requested if the model repeats the same subject. To split the whole scene, select the original photo and make it visible first.

Splitting **Part 2** again produces **Part 2.1**, **Part 2.2** and so on. Split **Part 2.1** for **Part 2.1.1** and **Part 2.1.2**. Names you supply to Ming take priority.

## Choose what changes

- **Edit** works on the selected source picture. Without a selection it edits the entire layer. A painted selection protects the surrounding pixels. Write an instruction and choose **Generate edit**. Qwen accepts an additional reference with a mask. Fibo Edit Turbo uses a single source for masked edits.
- **Place** lets you click anywhere on the canvas, including transparent space. Drag outward to draw a circle, drag its rim to resize it or drag inside to move it. The slider shows the radius in image pixels. Describe the addition and choose **Generate object**. SAM cuts out the new object. Drag it into position and choose **Place object** or **Cancel**.
- **Create** generates a new picture layer. **Expand** extends the visible composition and places the generated border beneath your layers.
- **Add** brings in another image or a solid color. A single imported picture can be positioned before you choose **Place image** or **Cancel**. Drag rows to reorder layers. Use the eye to hide a layer, the lock to protect it and the properties panel to adjust color, opacity, blending or geometry.

**Edit**, **Repair**, **Place** and **Create** each remember their own **Choices** setting in this browser. **Add → Generate picture** opens Create. Choose one to four results. Each runs in turn with its own seed. Click a thumbnail or use the left and right arrow keys to compare results on the canvas. Keeping a choice adds only that one. Reopen the set from **Images** to use another. Turn on **Draft** for a lower resolution and choose **Generate draft**.

**Smart edges** is optional. While placing a cutout or editing its layer, turn it on to soften halos and bridge tiny gaps along the outline. Hover over the setting to hide the green outline while you compare. You can turn it off at any time on the layer. With a saved selection in **Edit**, enable **Smart edges** before generating to blend the edit inward along the selection. Pixels outside the selection stay unchanged.

Press **Esc** to stop a running task, including selection, a model download or generation. This stops the remaining choices too. You can keep your instruction and try again. A model may need to finish its current operation before it stops.

Open **WanDini settings** in the top bar to choose browser defaults from the available Deepy templates and WanGP image upsamplers. **Auto** shows the suggested choice. You can override it for one job. First use may download weights. WanDini fits the working size to the model's pixel limits. Check each model's usage terms, including the noncommercial license for Fibo RMBG 3.0.

## Enlarge an object or picture

Drag a corner, change a layer's dimensions or click the canvas dimensions and choose **Scale all layers to fit**. When the displayed size exceeds the source pixels, WanDini starts a 2× upscale while you resize. You can keep dragging. The sharper picture appears at the current size and position as soon as it is ready. Further enlargement can use another 2× step. WanDini reuses completed steps on the same server. Choose a 2× upsampler or **Off** in settings.

For one combined image, choose **Upscale** on the left, pick an image upsampler and adjust **Multiplier**. The displayed dimensions are the final canvas size. For an intermediate value, WanDini uses the smallest supported factor at or above the request and downsamples with Lanczos. For example, Kandinsky ImageSR Flash renders at 2× for a 1.7× request. The largest available factor depends on the model and the size of the intermediate image.

## Suggest or execute edits with Deepy

Editing works with Deepy switched off. To use **Deepy**, enable Deepy Prime with a supported engine. Click **Deepy** at the bottom of the toolbar and choose a mode.

WanDini saves new Deepy edit requests with the image project. In Deepy Prime, open **History** and choose **WanDini** to review them. Each planning call, retry or execution step has its own conversation. Choose **Open in WanDini** to return to the image. Older requests that ran in temporary sessions are unavailable.

Open **Spellbook** (**Saved instructions** in Classic) in the top bar. On a narrow screen, look for the book icon. You can choose an entry on the project screen and then open an image, or choose one while editing. Deepy fills in the prompt for review. Nothing runs until you ask.

To keep a prompt, write it in Deepy, choose **Save spell** (**Save** in Classic) and give it a name. Choosing a saved instruction in Deepy keeps your current mode, reference images and inspection settings. The library stays in this browser and is shared between both sets of labels. Use the trash icon and confirm **Remove?** to delete an entry.

### Suggest

Start here to approve each change yourself. Try “Move the title to the top, make it coral and warm the photograph.” WanDini remembers both Suggest options in this browser across projects and restarts. Configured engines may be remote.

- **Use layer information** shares layer names, text and layout. It starts on. Turn it off to share only your request and the selected layer number. Deepy can then suggest changes to that layer or add new lettering.
- **Inspect a picture of the canvas** sends a rendered preview to the visual inspector, even if layer information is off. It starts off. Enable it when Deepy needs to see the picture.

Use **Prev** and **Next** or the left and right arrow keys to preview one pending suggestion at a time. **Apply suggestion** keeps it on the current image, marks it **Applied** and moves to the next pending step. You can also check several local edits and apply them in one undo step.

For **Select**, **Edit** or **Split**, open the suggested tool, check its prompt and run it when ready. The step counts as applied only when you keep the result. **Back to suggestions** returns to the list without accepting the preview. After a split, you can choose which new layer a later step should affect.

Close the list to keep editing. Reopen it from **Deepy → Suggest → Resume suggestions** on the same image, even after restarting WanGP. Undoing an edit restores its suggestions to the pending list.

### Execute

Describe the finished picture. For example, try “Lift the dog, fill the background where it sat, make it smaller and move it to the right. Add the headline SNOW in the open space on the left. Check that the entire word fits.”

**Execute on draft** lets Deepy run up to eight editing steps. It uses the layer list and sends a rendered picture to the visual inspector before editing and after each step. These checks are required in Execute and leave your Suggest options unchanged. Deepy can correct a mistake or undo a step. It can miss details, so check the final picture yourself.

- Deepy can arrange layers, add editable text and color, select or lift subjects, paint masks, repair, split, edit, create, place, expand and upscale. **Add reference** supplies a picture to insert or use as an editing reference.
- Ask for textured 3D and give a rotation in degrees to pose an object. Ask for photo relief for a simpler shape. You can also request SVG, 3D or video output. For video the inspector checks four sampled frames.
- Models run automatically and may download. Your WanDini model defaults apply. Files generated in the image workspace stay there even if you cancel or discard the draft. The default FLiTo model is for non-commercial research.
- Keep the image open so WanDini can render each step. Press **Esc** to stop. Click a thumbnail to examine that step and open **Inspection** to see what the inspector found.
- **Keep draft** applies the composition as one undoable edit. **Cancel** leaves your canvas unchanged. Reopen a finished draft from **Versions → Task history**. If the image has changed, choose **Review in a copy**.

## Save, recover and export

Projects autosave on the WanGP server. **Versions** saves a named snapshot, restores a snapshot as an edit or creates a separate copy. If another tab edits the project, keep your unfinished work with **Save a copy**.

Click a tool’s preview thumbnail to open WanGP’s image viewer. Use the wheel or pinch to zoom, drag to pan and use the arrows to compare images. The download icon on a thumbnail saves the PNG directly. **Esc** closes the viewer.

**Images** contains pictures from Create, Edit and Place. Click the label below a thumbnail to bring the entire image or a cutout into the current layout, even after further edits. **Versions → Task history** lists recent tasks separately. **Review in a copy** opens an earlier layout in a separate project.

Select an object and click **Gallery** on its toolbar to send just that cutout as a transparent PNG. This also works before you separate a subject. While posing a 3D object or after placing it, **Gallery** offers **2D image** for the current view or **3D model** for a GLB with the current rotation and embedded textures. You can keep adjusting the pose after exporting.

The filename comes from **Object name** on a selection or the layer name on a separated object. A different pose exported under the same name becomes a separate file, such as `Robot (1).glb`. WanGP can reuse an identical file.

Each image has its own WanGP workspace under **WanDini** for generated media, including intermediate edits, repairs and upscales. The **Gallery** button sends the selected object to the workspace you are viewing in WanGP. Use **Export → Send canvas to WanGP gallery** to copy the entire composition there.

**Export** saves a full-size transparent PNG of the visible composition or sends it to the WanGP gallery. For an editable backup, download a project ZIP and reopen it with **Open project ZIP**. It contains the current layout, masks and original pictures, including hidden layers. It excludes previous versions, undo history and pending results. Share a PNG when the recipient should only see the finished picture.

Choose **Export** and then **Upscale, SVG, 3D or video** to use the visible composition.

- **Upscale** enlarges the canvas and places one upscaled picture above the hidden originals. Export a PNG from WanDini to retain transparency even if the WanGP gallery saves JPEGs.
- **SVG** generates a new drawing from the picture.
- **3D with textures** uses the chosen textured 3D template. Use a single centered object with a transparent background for best results.
- **Video** uses the picture as the first frame. Choose a template, describe the motion and preview the result before downloading it.

Open **Versions → Task history** to download a mesh or clip, or find it in the gallery of that image’s workspace.

## Shortcuts

Press **O** to pick a subject, **V** to move a whole photo, **T** for text, **A** to select, **B** for the repair brush and **E** to erase from a mask. Use the wheel to zoom, **H** to toggle Pan, and **0** to fit the picture. **Ctrl Z** undoes an edit and **Ctrl Shift Z** redoes it.

---

> Applies to: Using WanDini in WanGP for image composition, subject selection, background repair, generated layers, Christmas terminology, the Spellbook, Deepy Prime Suggest and Execute modes, visual checks, versions, recovery and export.
