<!-- Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) -->
# WanGP Manager

WanGP Manager is the experimental desktop app for installing, launching and updating WanGP on Windows and Linux. It can set up Python and dependencies for a new installation or use a copy of WanGP you already have.

[Install WanGP](#install-wangp) · [Add an existing installation](#add-an-existing-installation) · [Start WanGP](#start-wangp) · [Update WanGP](#update-wangp) · [Roll back](#roll-back-to-a-saved-version) · [Free disk space](#free-disk-space)

If you prefer to set up Python and install packages yourself, follow the [manual installation guide](INSTALLATION.md).

## Download Manager

**Windows x64** — Download and run [WanGPManager.exe](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager.exe), then open WanGP Manager.

**Linux x86_64** — Download [WanGPManager-x86_64.AppImage](https://github.com/deepbeepmeep/WanGP/releases/latest/download/WanGPManager-x86_64.AppImage). Open a terminal in the download folder and run

```bash
chmod +x WanGPManager-x86_64.AppImage
./WanGPManager-x86_64.AppImage
```

## Install WanGP

1. Open **Install / Add** and choose the WanGP version you want. Manager uses the [official WanGP repository](https://github.com/deepbeepmeep/WanGP) by default.
2. Select your GPU. Manager shows the recommended installation profile, Python version and PyTorch build. If the GPU is missing, check its driver and choose **Refresh hardware**.
3. Choose a new or empty **Installation folder**. If the folder already contains WanGP, [add the existing installation](#add-an-existing-installation) instead.
4. Choose **Download and prepare** for an online installation or **Prepare installation** for a local copy. Manager may download files while it checks dependencies.
5. Review the summary and choose **Install WanGP** to install Python and the selected packages.

On Windows, Manager uses your existing Git installation when available. If Git is missing, Manager automatically downloads and verifies a private copy of MinGit for plugin installs and updates. It also checks when you start an existing installation. This requires no administrator access and leaves your system PATH unchanged.

If the Git download fails, you can still start WanGP. Check **Console & logs** and start WanGP through Manager again when you’re online. Manager retries the download automatically.

## Add an existing installation

1. Open **Install / Add → Use existing installation**. Select the folder containing `wgp.py` or the root of a managed installation.
2. Check the detected Python environment. Manager looks for the saved environment and local `env_uv`, `venv`, `.venv` and `env` folders. It selects a single compatible match automatically.
3. If needed, use **Choose another Conda environment or Python** to select a Conda environment or browse to the Python executable you already use.
4. Choose **Add installation**. Registration leaves your packages, models, plugins and settings in place.

You can launch a registered installation even if Manager cannot update it. To update an existing copy, you need a WanGP Git checkout and a virtual or Conda environment. On Linux, install Git first. Conda environments also require Conda. Stop WanGP and commit or stash changes to tracked source files before updating. Allow disk space for a second environment so you can roll back.

## Start WanGP

On **Overview**, select the installation and choose **Start WanGP**. If an update is available, choose **Start current version** to keep using your installed build. You can start it while Manager checks for updates or while offline.

Choose **Open in App** for a dedicated window or **Open in Browser** for a browser tab. Both connect to the same running server. Download models, generate media and use Deepy inside WanGP. To reuse existing checkpoints, add their folders in WanGP's configuration.

If launch fails, expand **Console & logs** on **Overview** to inspect startup messages. **System information** shows details about your setup.

### Appearance

Under **Preferences → Appearance**, choose **System** (the default), **Light** or **Dark** and save. The sun or moon in the header switches Manager's theme immediately.

- **Open in App** uses the saved theme for new windows. Close and reopen an existing app window to apply a change. The server stays running.
- **Apply theme to WanGP in browser** is on by default. **Light** and **Dark** apply to newly opened WanGP pages. **System** follows your browser. Turn the option off to leave the choice to WanGP. Existing tabs, browser settings and WanGP's color palette stay unchanged.

## Update WanGP

**Overview** checks for WanGP and Manager updates separately. To check only when you choose, turn off **Preferences → Updates → Check for updates on startup** and save. Each product has its own check button on **Overview**.

| Goal | What to choose |
|---|---|
| Update and launch | On **Overview**, choose **Update & Start**. |
| Review changes without launching | Choose **Update WanGP → Review update**. Check the environment, optional kernels and installed plugins, then confirm **Update WanGP**. |
| Try an older build or change packages | Under **Update WanGP**, expand **Choose another version or change dependencies**. Choose the version and options, then select **Prepare changes**. |
| Compare builds with the same version number | Open **Build history** to compare commit IDs, dates and messages. **WanGP release notes** shows entries from the README's **Latest Updates** section. Some builds share one entry. |

With **Update & Start**, a source-only update to a recognized installation can proceed immediately. Manager asks for confirmation before replacing kernels, creating an environment or adopting an existing checkout.

If Manager detects a damaged download while preparing an installation or update, it retries the same build **once**. Manager downloads a fresh copy and continues automatically if it passes verification. If the retry fails, Manager reports the error and leaves your current installation unchanged.

Manager keeps the selected source revision separate from your Git branches. After updating, launch through Manager or WanGP's installation scripts to use the selected environment. Activating an original Conda environment by its old name still selects that original environment.

### How kernel updates use disk space

**Preferences → Updates → Update compatible WanGP kernels in place** is on by default. When only WGPKernels, SageGP, SparseGP or the WanGP GGUF kernels need an upgrade, **Automatic** can reuse a private environment that Manager created. The preview lists each version change. The kernel's major version, Python, PyTorch, GPU build and wheel compatibility tags must stay the same.

For an in-place update, Manager backs up the replaced kernel files and package metadata for rollback. Other package changes use a separate Conda clone or a new virtual environment. Manager also keeps imported originals and environments shared with another installation separate from package changes. Turn off the preference to use a separate environment for every package change.

## Roll back to a saved version

Open **Update WanGP → Saved versions and rollback**. Select a saved version, choose **Preview restore**, then review the source and environment before choosing **Restore this version**. Manager restores the saved kernels by default. When the current kernels are compatible upgrades, the preview offers **Keep newer kernels**.

- **Pin** protects the current or a saved version from removal. If you pin the current version, it stays pinned when an update moves it into rollback history. Choose **Unpin** to allow removal.
- Manager keeps all rollback points by default. To set a limit for this installation, enable automatic removal, choose how many unpinned versions to keep (at least one) and choose **Save rule**. Pinned versions are extra. Cleanup runs after the next successful update. Saving a rule or restoring a version leaves the history intact.
- **Remove** permanently discards a rollback point. Manager keeps imported environments and files still needed by the active installation, another saved version or another registered installation.

## Free disk space

**Before cleanup**, reconnect temporarily offline drives and register other copies of WanGP that share your environments. This lets Manager check which files are still in use.

Open **Storage → Scan disk usage** to measure the selected installation and Manager's folders. Previews and the dependency cache live on the installation drive. **Preferences → Manager information** shows where Manager keeps its installation list and preferences. Logs and shared Python runtimes also use Manager's data folder.

| What to clean | Where to go |
|---|---|
| Unused installation previews | **Storage → Remove old previews** removes unused previews older than seven days for the selected folder. Manager also does this when preparing a new plan and removes successfully applied plans immediately. |
| Cached packages and builds | **Storage → Prune cache** asks uv to remove unused cache entries and cached build environments. The amount freed can be smaller than the cache size. |
| Temporary media | In WanGP, open **Configuration → Outputs → Gradio Media Cache → Check Cache Size**. |
| Saved versions and environments | Open **Update WanGP → Manage environments → Show environments** to see which installations use each environment. |

### Review shared environments

Each installation has its own row showing its folder, active release, saved releases and named command-line environments. Choose **Scan disk usage** to measure environments and saved kernel packages. A version's footprint includes shared files. Its reclaimable space can be zero if other versions still need those files. These estimates exclude models, outputs and source caches.

Choose **Remove selected versions** to discard selected rollback points permanently, or **Remove unused environments** to remove unreferenced environments that Manager can verify it created. This can include partial builds left by failed updates. Review the folders to keep or delete before confirming. The estimate includes unused kernel backups and excludes files still linked elsewhere.

### Forget a removed installation

If you permanently deleted an installation, open **Storage → Registered installations**, verify the full path and confirm **Forget installation**. This only removes the registration. Future cleanup will no longer check that installation for shared environments. To register it again, use **Install / Add → Use existing installation**.

## Update Manager itself

Under **Preferences**, choose **Check for Manager updates**, then **Download latest Manager**. Close Manager before running the new download. On Windows, the installer selects **Update in place** by default and preserves your installation list and preferences. On Linux, make the new AppImage executable and launch it as shown under [Download Manager](#download-manager).

---

> Applies to: WanGP Manager on Windows x64 and Linux x86_64, including guided installation, existing environments, launching, updates, rollback, storage cleanup and Manager preferences.
