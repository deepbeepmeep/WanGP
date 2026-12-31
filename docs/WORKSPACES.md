# Gallery Workspaces

Gallery workspaces help you separate and organize media for different projects. Each workspace remembers which images, videos, and audio files appear in WanGP's galleries, which item is selected, and which gallery tab was open.

Use workspaces when you want to:

- keep unrelated projects out of each other's galleries
- return to a useful media collection after restarting WanGP
- give a Deepy session its own collection of source files and results
- browse more media than the main gallery displays at once
- move, copy, package, or remove groups of gallery items

## What a workspace saves

A workspace saves the state of the **Image / Video Gallery** and **Audio Gallery**, including:

- the ordered list of media in each gallery
- the selected image/video and selected audio
- whether the selection was following the latest result
- the active gallery tab
- the selected video time, when available

**Shared Output Folders** is the default storage mode. These workspaces store references to the original media files:

- the same file can appear in more than one workspace without using additional disk space
- copying an item to another workspace adds another reference, not another file
- deleting a workspace removes the collection but leaves its media files on disk
- moving or deleting a referenced file outside WanGP makes it unavailable when the workspace is restored

This is different from a **Deepy Prime session workspace**, which is a real folder where Prime can create drafts, plans, prompts, and other project files. A dedicated Deepy session may have both: a private file workspace for working documents and a gallery workspace for media.

### Dedicated media folders

In **Configuration > Outputs**, set **Default Storage for New Workspaces** to **Dedicated Folder per Workspace** to give new workspaces independent media folders. Images, videos, audio and 3D outputs go into that workspace's folder. Imports and copies from other workspaces create independent files, including known companion files. This uses more disk space but makes projects easier to back up independently. Existing workspaces keep their current mode.

Expand **Shared Workspace Output Folders** in **Configuration → Outputs** to edit the video, image, audio and 3D paths. This section starts collapsed. Existing shared workspaces keep using these paths even when new workspaces use dedicated folders.

**Workspaces Root** contains the workspace definitions and the default dedicated folders. New folders use the workspace name, with a number such as **My Project (2)** only when necessary. Characters that cannot be used in filenames are replaced. Renaming a workspace updates its name and JSON filename while keeping its media folder stable. The workspace selector uses 🔗 for shared output folders and 📁 for a dedicated folder. Deepy, MCP and custom icons carry a small storage badge. Showrunner, Avatar and Studio always use dedicated folders and keep their app icons alone. Hover over the selector to see the storage mode.

Open the manager's **Shared Storage / Folder Storage** button to convert an existing workspace. The preview shows media/file counts and size. Converting to dedicated storage copies and verifies files, retaining the originals. Missing media must be restored first. Converting back to shared references keeps existing files in place; subsequent generations use the shared output folders. Finish or clear queued work before converting.

Gallery Manager shows **Shared references** or **Dedicated folder**. Dedicated workspaces display their full server folder path. Use **Change Folder**, enter an absolute folder path on the WanGP server, preview the copy, then choose **Copy and Use Folder**. WanGP copies and verifies the gallery media and companion files, switches future outputs and agent file access to the new location, and retains the originals. Existing target files are preserved; unrelated files are not added to the gallery. Agents assigned to the workspace can access the target folder’s contents. A target cannot overlap another workspace’s folder. Finish or clear queued jobs first. Custom folders can be outside Workspaces Root and must be backed up separately.

Use **Import** to add files from a folder. Ejected files stay on disk without reappearing. Archiving retains the media folder. When deleting a workspace, check the confirmation for any linked app data and media that will move to the trash.

## Create and switch workspaces

The workspace selector is beside the gallery tabs in Gradio and in the gallery header of the Deepy Web app.

The main gallery lists your own workspaces and one current or recent workspace each for Deepy, MCP and each registered app category. A glowing icon identifies a live session. You can open that workspace while the session works, or keep browsing elsewhere. The manager gives you access to the full history.

For each category, the picker favors a live session, then the current conversation, then the most recently used session. It uses gallery activity for older workspaces without a session timestamp. The visible rows are sorted by most recent gallery activity, with alphabetical order for ties. Creating a workspace or changing the list or order of media counts as activity. Selecting or renaming a workspace leaves its activity time unchanged.

Showrunner and Studio use production titles. Avatar uses the cast names. A number such as **(2)** distinguishes galleries that would otherwise have the same name. You can rename a gallery without changing the app's project folder or session ID.

**Deepy Jobs** uses one shared **Scheduled Jobs** gallery. In Deepy History, choose **Deepy Jobs** to browse the saved conversation for each job. Deleting the workspace leaves jobs, conversations, publications and files in place. The next run recreates the workspace.

- Select a workspace to replace both galleries with its saved collection.
- Click **+** to create a new, empty workspace.
- Use the pencil to rename a workspace. Renaming a dedicated Deepy workspace also renames its conversation.
- Use the trash button to delete a workspace. WanGP selects the workspace at the same position in the list, moving up one place if you deleted the last entry.

Ordinary workspaces keep their media on disk. A conversation that simply uses a selectable workspace remains independent. Deleting a dedicated Deepy workspace also moves the conversation and its private files to the trash. Showrunner and Studio move the associated production, chat and media to the app’s trash. An Avatar workspace covers all conversations with that cast. The confirmation shows how many will move to the trash. Saved avatars and voices stay available.

Deleting a production inside Showrunner or Studio also removes its workspace entry. Avatar keeps the shared entry until you delete the last conversation with that cast. The app handles its own files. Removing the entry leaves any separate gallery folder on disk.

End an active Deepy session or disconnect the MCP session using a workspace before deleting it. A workspace with jobs still writing to it is also protected.

If every workspace is removed, WanGP creates a new empty **Default** workspace. Ordinary workspace names must be unique.

Workspace selection and gallery changes are synchronized across open Gradio pages and the Deepy Web app. Wait for your own generations and requests you send directly to Deepy to finish before changing workspaces. You can switch workspaces while a Plugin or MCP agent works in the background.

## How workspaces connect to galleries

The active workspace owns the gallery lists, order, and selections. New generated or imported media are added to that active collection. Selecting, reordering, ejecting, or importing media updates the workspace automatically; there is no Save Workspace button.

**Configuration > General > Media Visible per Gallery** controls how many of the newest items appear in the normal galleries. It does not remove older items from the workspace. Choose **All** (`0`) to show the complete collection in the main galleries, or use a smaller number to keep large galleries responsive.

When only the latest items are visible:

- older items remain saved in their original order
- ejecting a visible item brings the next older item back into view
- generating new media does not discard earlier results
- the workspace manager can browse and manage the complete collection

If the latest item is selected, a new output becomes the selection automatically. If you intentionally selected an older item, WanGP keeps that selection and viewing position.

## Use the workspace manager

In Gradio, click the **magnifier** beside the workspace selector to open the full-screen workspace manager. The manager is not available in the compact Deepy Web app.

Use the filter on the left to browse **Users**, **Deepy**, **MCP** or a category registered by an enabled plugin, such as **Showrunner**, **Avatar** or **Studio**. Choosing a category opens its current or most recent workspace. The adjacent list includes older workspaces in that category. The pencil, trash and plus buttons rename, delete and create workspaces.

Switch between **Images / Videos** and **Audio**. The grid is ordered from oldest to newest. Items marked **In gallery** are among the newest items currently shown in the normal gallery; every other item is still part of the workspace.

Select an item to view its available generation properties. For video, use the play control to inspect it. The manager loads large collections in pages, so you can organize a workspace without displaying every original media file at once.

### Select several items

- Click a tile to select it.
- Ctrl-click on Windows/Linux or Cmd-click on macOS to toggle individual items.
- Shift-click to select a range on the current page.
- Drag a rectangle from empty space between tiles to select an area.
- Use **Select page** to select every item on the displayed page.

Selections remain active while moving between pages.

### Reorder media

Drag a selected tile to move the entire selection before another item. While dragging, hover over a page arrow to move to another page, then drop the selection at its destination. Use **Move to start** or **Move to end** for large collections.

Order matters because the normal gallery shows the last N items in workspace order. Reordering therefore changes which items receive the **In gallery** badge and appear in the compact gallery.

### Workspace actions

- **Eject** removes the selected entries from the current workspace but leaves their files on disk. Use this to clean up a collection safely.
- **Copy to workspace** adds references to a shared destination or independent file copies to a dedicated destination.
- **Move to workspace** performs the same destination import, then ejects the source entries. Original files remain on disk for other collections that may reference them.
- **ZIP** downloads selected media and known companions together, without re-encoding.
- **Import** copies uploads into the workspace's dedicated folder or the configured shared output folder. Original filenames are preserved when possible. Reimporting the same file reuses it; a different file with the same name receives a numbered suffix.
- **Delete files** permanently deletes the selected files and removes their references from every workspace. It requires confirmation and waits for Deepy and generation to become idle. Use **Eject** instead unless the files themselves should be erased.

**Delete files** permanently removes media. Deleting an app workspace can move the app's media into its trash together with the linked project.

## Deepy sessions and workspaces

Deepy's multisession setting controls how saved conversations use gallery workspaces:

- **Multisessions with selectable Workspace** is the default. Deepy uses the workspace you choose in its workspace selector, or the one shown when the conversation starts working. Browsing another workspace in the main gallery does not move the conversation. Use this when several sessions should share or switch among common media collections.
- **Multisessions with dedicated Workspace** creates a separate gallery workspace for each conversation. Use this when every Deepy project should stay self-contained.

The workspace picker highlights Deepy’s active workspace with a slow blue glow around its icon. With reduced motion enabled, the glow stays still. Browsers without styled dropdowns show **Live** instead. The default icons are 🤖 for Deepy and 🔌 for MCP. An agent’s custom icon takes precedence. In dedicated mode, Deepy's Web gallery is locked to its current session workspace. The main Gradio gallery may browse another workspace, but Deepy's next import or request returns its media workflow to the dedicated collection.

A dedicated workspace is owned by its Deepy session:

- rename the session to rename its workspace
- delete the session to delete its workspace record
- resume the session to restore its workspace and media references
- use either the session controls or the workspace controls to rename or delete the pair

Deleting a Deepy session or dedicated workspace does not delete the referenced media files. Session media portability is a separate choice: **Keep links to Gallery files** relies on the originals, while **Copy Gallery files into each session** keeps session-owned copies. See [Deepy sessions and workspaces](DEEPY.md#sessions-and-workspaces).

Session assignment and media storage are separate choices. A session-owned workspace may use either storage mode. With dedicated media storage, Deepy's output filesystem root is that workspace's folder. Prime retains a separate writable folder for documents and drafts, and existing output files retain their create-only protection. Explicit selected-folder and Read Everywhere permissions still apply.

## When a Plugin uses Deepy

When Showrunner, Soulmancer or another Plugin starts a Deepy job, you can keep browsing your current workspace. Open the Plugin's workspace to follow its results live, or switch to another workspace at any time. All media Deepy generates for that job still go to the workspace assigned when it started. That workspace is protected from deletion during the job.

The Deepy window follows the Plugin’s conversation even if you are viewing a different gallery. Look for the highlighted 🎬 Showrunner, 👤 Avatar or 🎭 Studio icon in the workspace picker. A Plugin that keeps the conversation open between turns keeps its workspace highlighted during those pauses.

Your own Deepy conversation returns when the job ends. Its next request uses the same workspace rules as before.

## MCP agent workspaces

**Configuration > Agents > MCP Agent Workspace** defaults to **Create a Workspace per Agent**. Each agent gets a separate gallery and dedicated media folder, even when your own workspaces use shared output folders. Agents can request shared storage when creating a workspace with `wangp_workspace(action="create", storage_mode="shared")`.

Choose **Use Selected Workspace** to have agents share the workspace selected when the first agent call arrives. Browsing elsewhere leaves that assignment in place. Saved choices and existing workspaces keep their settings. Restart after changing agent assignment.

When you resume the same Codex chat, WanGP reopens its workspace after either application restarts. A new chat gets a new workspace, even in the same project. Renaming a workspace preserves this association. If you delete or archive the workspace, the next request starts a new one.

This works when the client sends a stable conversation or agent ID. Other clients get a separate workspace per connection. They can save the `agent_context` returned by `wangp_workspace` and pass it again to resume. Older workspaces created before automatic matching remain available in the manager. WanGP cannot tell which chat created them. Disconnecting leaves files in place.

An MCP client can choose a workspace icon by passing a single emoji as `icon` with `action="create"`. To change it later, call `wangp_workspace` with `action="set_icon"`, the owning `agent_context` and the new `icon`. Use `icon=""` to restore the default. Attaching to an existing workspace gives the client no permission to change its icon.

Agents add generations and media edits to their assigned workspace without switching the workspace, gallery or gallery tab you are viewing. If you open that workspace meanwhile, new media appear as the agent creates them. Agents can also edit or analyze media while a generation is running. A workspace cannot be deleted while an agent is adding media to it.

This keeps agents out of your view, not out of your collections: when you ask an agent to work in a particular workspace, it attaches to that workspace and its media goes there. **Configuration > Agents > Workspaces Agents Can See** decides which workspaces agents can list and work in:

- **Their Own Workspaces**: only the workspaces the agent was given or created.
- **Their Own and Your Workspaces** (default): also the ordinary workspaces you created.
- **All Workspaces** also includes dedicated Deepy conversations, plugin workspaces and other agents' workspaces.

The setting applies immediately, without restart. It also governs your selection. An agent asked about "the selected image" reads what you selected in the gallery you are viewing, when it may see that workspace. Browsing, reading media settings, inspecting media, discovery, file IO and job polling never change your view either, and media an agent adds never become your selection. Agents leave Deepy's workspace association intact. When you send Deepy a request directly, it still switches the gallery to its own workspace.

These are organizational boundaries, not private accounts. The current shared-user policy still permits workspace discovery/attachment, common queue visibility and cancellation of other agents' queued jobs. More granular permissions are planned separately.

## Synchronization between pages

The Deepy Web app and all open Gradio pages share workspace selection, gallery contents, media order, and selections while connected to the same WanGP process. A change on one page is reflected on the others.

Each Gradio page's unsent generation form remains independent. Changing the model, prompt, or input fields on one page does not rewrite another page's draft. Workspaces synchronize completed generations and gallery state, not unfinished form entries.

In dedicated-session mode, the Deepy Web gallery deliberately continues to show its session-owned workspace even if someone browses another workspace in Gradio.

## Last activity, protection, and automatic archiving

The workspace manager displays **Last Activity**, based on the most recent media addition, removal, or reorder. Merely viewing, selecting, renaming, or protecting a workspace does not make it active again.

Click the **lock** to protect an important workspace from automatic archiving. Click the **broom** to choose how long an unlocked workspace may remain inactive: one to three weeks, one to eleven months, one year, or disabled.

Archiving runs when WanGP starts; it is not a background cleanup timer. When an unlocked workspace is older than the selected period:

- the workspace disappears from active selectors
- its media files remain at their original locations
- a dedicated Deepy session associated with it is also hidden from the active session list

**Recommendation:** leave automatic archiving disabled until you have established a cleanup routine. If you enable it, lock every active or long-term project.

### Restore an archived workspace

There is currently no restore button. To restore one manually:

1. Stop WanGP.
2. Open the configured workspace folder, normally `workspaces/`.
3. Move the workspace JSON file from `workspaces/archives/` back into `workspaces/` without overwriting another file.
4. Set `archive_protected` to `true` in that JSON so it is not archived again at the next startup.
5. For a dedicated workspace, remove `archived_at` from the matching Deepy session's `session.json`.
6. Restart WanGP.

The workspace and session reappear if their referenced media still exist.

## Storage and backups

Workspace definitions are stored under **Configuration > Outputs > Workspaces Root**, normally `workspaces/`, with readable filenames such as `My Project.json`. Names receive a numbered suffix only when needed. On upgrade, existing workspace JSON files, including archived ones, are renamed automatically. Existing dedicated media folders and workspace associations remain unchanged. Deepy session folders receive readable names separately; links from shared workspaces follow the session.

Missing files and unavailable Deepy sessions are skipped when opening a gallery. What happens to their references depends on why the media is missing:

- **Its folder cannot be reached** (an unplugged or offline drive, a folder moved away) or **its Deepy session is unavailable:** the workspace keeps the reference. Reconnect the drive, or restore the folder or the session, and the media returns at its place when you reopen the workspace.
- **Its folder is there and the file is not:** the file was deleted. Its reference is removed the next time the gallery is saved, so workspaces do not accumulate entries for media that no longer exists. A file restored later must be imported again and is added at the end of its gallery.

The manager also handles files that disappear while it is open. Storage conversion reports the missing media a workspace still references and waits for it to be restored; it does not silently discard it. Explicitly deleting media through the manager still removes its references.

`--workspaces-dir FOLDER` overrides the configured root for Gradio, Deepy Web and standalone MCP. Move the complete root before changing its location and restart WanGP. Include archives and agent context records.

A backup of the complete root includes dedicated workspace media. Shared workspaces still reference files elsewhere: back up those folders separately. Relative paths keep dedicated media usable when the complete root is relocated. Deepy conversations and their document folders have their own session storage and backup requirements. For selected media, the manager's **ZIP** action is the simpler option.

## Recommended workflows

- **Quick experiments:** use one ordinary workspace and eject rejected results periodically.
- **Separate client or creative projects:** create one ordinary workspace per project and give each a clear name.
- **Long Deepy productions:** use multisessions with dedicated workspaces so conversation context and gallery media stay aligned.
- **Shared source library:** use selectable workspaces and copy references into project workspaces without duplicating files.
- **Small main galleries:** set a modest **Media Visible per Gallery** value and use the manager for older media.
- **Safe cleanup:** eject first; use permanent deletion only after confirming the same files are not needed by another workspace.
- **Long-term retention:** protect the workspace, and back up both its definition and its referenced media.

---

> Applies to: Creating, selecting, synchronizing, managing, archiving, restoring, and backing up WanGP gallery workspaces; their relationship to galleries, media files, Deepy sessions, and the Gradio workspace manager.
