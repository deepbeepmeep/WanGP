# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Exchange only WanGP's private kernel packages in a Manager-owned environment."""

import base64
import copy
import csv
from contextlib import ExitStack, suppress
import os
import re
import shutil
from pathlib import Path
from urllib.parse import unquote

from .environments import interpreter_path, read_registry
from .resolution import load_resolution
from .state import InstallError, digest, file_hash, inside, plain_path, read_json, sync_directory


# Distribution -> release repository, import directories. Never move a namespace
# shared with another distribution, a script, a .pth file or an arbitrary path.
KERNELS = {
    "wgpkernels": ("WGPKernels", {"wgpkernels"}),
    "sagegp": ("SageGP", {"sagegp", "sageattention"}),
    "sparsegp": ("SparseGP", {"sparsegp", "spas_sage_attn"}),
    "llamacpp-gguf-cuda": ("kernels", {"llamacpp_gguf_cuda"}),
}


def _wheel(name, package):
    version = package.get("version", "")
    archive = package.get("archive", {})
    url = archive.get("url", "")
    sha = archive.get("hashes", {}).get("sha256", "")
    repo, _ = KERNELS[name]
    prefix = f"https://github.com/deepbeepmeep/{repo}/releases/download/"
    filename = name.replace("-", "_") + "-" + version + "-"
    if (not re.fullmatch(r"\d+\.\d+\.\d+(?:\+[a-z0-9.]+)?", version)
            or not re.fullmatch("[a-f0-9]{64}", sha)
            or not re.fullmatch(re.escape(prefix) + r"[\w.-]+/" + re.escape(filename) + r"[\w.]+-[\w.]+-[\w.]+\.whl", unquote(url))
            or re.search(r"[^a-zA-Z0-9_.:/%+-]", url)):
        return None
    return {"version": version, "url": url, "sha256": sha}


def _compatible(old, new):
    # These four projects publish numeric x.y.z versions. The local version
    # identifies the GPU/Torch build, followed by the Python, ABI and OS tags.
    def parts(wheel):
        release, _, build = wheel["version"].partition("+")
        return tuple(map(int, release.split("."))), build, unquote(wheel["url"]).rsplit("-", 3)[1:]
    a, *old_tags = parts(old)
    b, *new_tags = parts(new)
    return a[0] == b[0] and a < b and old_tags == new_tags


def _packages(directory):
    try:
        import tomllib
    except ModuleNotFoundError:
        from pip._vendor import tomli as tomllib
    with (Path(directory) / "pylock.toml").open("rb") as stream:
        entries = tomllib.load(stream)["packages"]
    packages = {p["name"]: p for p in entries}
    if len(packages) != len(entries):
        raise ValueError("Ambiguous lock")
    return packages


def _exclusive(root, current, active, registrations, locks):
    from .checkpoints import owned_environment, shared_elsewhere
    environment = owned_environment(root, current, active)
    if environment is None:
        return False
    managed = current["ownership"] == "managed"
    app = root / "app" if managed else root
    registry = read_registry(app)
    for name, entry in registry["envs"].items():
        if name == ("WanGP" if managed else "WanGP Manager") and registry["active"] == name:
            continue
        if entry["type"] != "none" and (app / entry["path"]).resolve().is_relative_to(environment):
            return False
    return not shared_elsewhere(root, environment, registrations, locks)


def inventory(active):
    return (active.get("snapshot") or active["validation"])["inventory"]


def _site(environment, python):
    return inside(environment, "Lib/site-packages" if os.name == "nt" else "lib/python" + ".".join(python.split(".")[:2]) + "/site-packages")


def _overlaps(name, live):
    # Older standalone SageAttention and Sparge distributions install the
    # same import directories as the compatibility shims in our wheels.
    aliases = {key.replace("_", "-") for key in KERNELS[name][1]} - {name}
    return bool(aliases & live["packages"].keys())


def _roots(site, name, wheel, verify=False):
    module = name.replace("-", "_")
    info = f"{module}-{wheel['version']}.dist-info"
    metadata = inside(site, info)
    origin = read_json(metadata / "direct_url.json")
    if unquote(origin["url"]) != unquote(wheel["url"]) or origin.get("archive_info", {}).get("hashes", {}).get("sha256", wheel["sha256"]) != wheel["sha256"]:
        raise InstallError("environment_changed", f"Unexpected source for {name}")
    with plain_path(metadata / "RECORD").open(encoding="utf-8", newline="") as stream:
        files = {path: checksum for path, checksum, _ in csv.reader(stream)}
    roots = {path.split("/")[0] for path in files}
    if not {module, info} <= roots <= KERNELS[name][1] | {info}:
        raise InstallError("kernel_layout", f"Unsupported package layout for {name}")
    for key in roots:
        folder = inside(site, key)
        if not folder.is_dir():
            raise InstallError("kernel_layout", f"Missing package directory for {name}")
        if verify:
            for path in folder.rglob("*"):
                plain_path(path)
                if path.is_dir() or (path.suffix == ".pyc" and path.parent.name == "__pycache__"):
                    continue
                relative = path.relative_to(site).as_posix()
                checksum = files.pop(relative, None)
                if relative == info + "/RECORD" and checksum == "":
                    continue
                actual = base64.urlsafe_b64encode(bytes.fromhex(file_hash(path))).rstrip(b"=").decode()
                if checksum != "sha256=" + actual:
                    raise InstallError("environment_changed", f"Modified or unowned kernel file: {relative}")
    if verify and any(not path.endswith(".pyc") for path in files):
        raise InstallError("environment_changed", f"Missing files for {name}")
    return sorted(roots)


def upgrades(root, current, old_dir, new_dir, resolution, live, registrations):
    """Only take this path when *all* changes are compatible kernel upgrades."""
    if not current or not old_dir:
        return []
    active = current["active"]
    previous = load_resolution(old_dir, check_inputs=False)
    if any(previous.get(k) != resolution.get(k) for k in ("python", "platform", "machine", "profile", "amd_targets")):
        return []
    if live["python"] != resolution["python"] or inventory(active) != live:
        return []
    try:
        old, new = _packages(old_dir), _packages(new_dir)
        if old.keys() != new.keys() or any(live["packages"].get(n) != p.get("version") for n, p in old.items() if n not in KERNELS):
            return []
        changes = []
        records = current.get("kernel_wheels", {}).get(active["environment"], {})
        for name in sorted(new):
            if name not in KERNELS:
                if old[name] != new[name]:
                    return []
                continue
            record = records.get(name, {})
            before = record.get("active") or _wheel(name, old[name])
            after = _wheel(name, new[name])
            if not before or not after or live["packages"].get(name) != before["version"]:
                return []
            if before == after:
                continue
            if not _compatible(before, after):
                return []
            saved = record.get("saved", {}).get(after["version"])
            if saved and any(saved[key] != value for key, value in after.items()):
                return []
            changes.append({"name": name, "before": before, "after": saved or after})
        with ExitStack() as locks:
            if not changes or not _exclusive(root, current, active, registrations, locks):
                return []
        site = _site(root / active["environment"], live["python"])
        for change in changes:
            if _overlaps(change["name"], live):
                return []
            _roots(site, change["name"], change["before"])
        return changes
    except (OSError, ValueError, KeyError, InstallError):
        # A nonstandard environment, lock or unavailable registration must
        # still allow the normal isolated build.
        return []


def rollback(current, target, restore):
    """Reconcile only differences made by our own recorded exchanges."""
    changes = []
    records = current.get("kernel_wheels", {}).get(target["environment"], {})
    for name, record in records.items():
        version = inventory(target)["packages"].get(name)
        if version and version != record["active"]["version"]:
            saved = record["saved"].get(version)
            if not saved:
                raise InstallError("missing_kernel", f"The saved {name} wheel is unavailable")
            changes.append({"name": name, "before": record["active"], "after": saved})
    if not changes:
        return {}
    can_keep = all(_compatible(c["after"], c["before"]) for c in changes)
    return {"kernel_changes": changes, "can_keep_kernels": can_keep, "keep_kernels": can_keep and not restore}


def changed_inventory(original, changes, key):
    return {**original, "packages": {**original["packages"], **{c["name"]: c[key]["version"] for c in changes}}}


def _slot(root, slot, name):
    if name not in KERNELS or not re.fullmatch("[0-9a-f]{32}", slot):
        raise InstallError("invalid_checkpoint", "Invalid kernel backup location")
    return inside(root, f".manager/kernel-wheels/{slot}/{name}")


def exchange(root, operation, journal, current, service, registrations, locks, save):
    """Stage verified wheels first. Journal both halves before the first rename."""
    plan = journal["plan"]
    changes = plan.get("kernel_changes")
    if not changes or plan.get("keep_kernels"):
        return None
    active = plan.get("target_active") or current["active"]
    if not _exclusive(root, current, active, registrations, locks):
        raise InstallError("shared_environment", "Environment ownership changed. Prepare the update again.")
    environment = plain_path(root / active["environment"])
    live = service.inventory(environment)
    if changed_inventory(inventory(active), changes, "before") != live:
        raise InstallError("environment_changed", "Installed packages changed after preview")
    site = _site(environment, live["python"])
    records = copy.deepcopy(current.get("kernel_wheels", {}))
    wheels = records.setdefault(active["environment"], {})
    moves = []
    for change in changes:
        name, old, new = change["name"], change["before"], change["after"]
        service.runner.events({"type": "progress", "title": "Preparing Kernel Wheels", "message": f"{name} {old['version']} → {new['version']}"})
        if _overlaps(name, live):
            raise InstallError("kernel_layout", f"Another installed distribution shares files with {name}")
        outgoing = _slot(root, plan["operation_id"], name)
        if "slot" in new:
            incoming = _slot(root, new["slot"], name)
        else:
            incoming = inside(operation, "stage/" + name)
            requirements = inside(operation, name + ".txt")
            requirements.write_text(f"{name} @ {new['url']} --hash=sha256:{new['sha256']}\n", encoding="utf-8")
            python = interpreter_path(environment, service.kind)
            command = service.runtime.command("pip", "install", "--no-deps", "--require-hashes", "--link-mode", "copy", "--python", python, "--target", incoming, "-r", requirements)
            service.runner.run(command, env=service.runtime.environment(python))
        old_roots = _roots(site, name, old, verify=True)
        new_roots = _roots(incoming, name, new, verify=True)
        if any((site / key).exists() for key in set(new_roots) - set(old_roots)):
            raise InstallError("kernel_layout", f"Another package owns a directory needed by {name}")
        if "record" in new and file_hash(inside(incoming, new["record"])) != new["record_sha256"]:
            raise InstallError("environment_changed", f"The saved {name} package changed")
        outgoing.mkdir(parents=True, exist_ok=False)
        moves.extend((site / k, outgoing / k) for k in old_roots)
        moves.extend((incoming / k, site / k) for k in new_roots)
        record = next(k for k in old_roots if k.endswith(".dist-info")) + "/RECORD"
        saved = wheels.get(name, {}).get("saved", {})
        saved.pop(new["version"], None)
        saved[old["version"]] = {**old, "slot": plan["operation_id"], "record": record, "record_sha256": file_hash(site / record)}
        wheels[name] = {"active": {k: new[k] for k in ("version", "url", "sha256")}, "saved": saved}
    journal["kernel_moves"] = [[path.relative_to(root).as_posix() for path in pair] for pair in moves]
    save("exchanging_kernel_wheels")
    for source, target in moves:
        service.runner.check_cancelled()
        _move(source, target)
    return records


def _move(source, target):
    if target.exists():
        raise InstallError("recovery_conflict", f"Cannot overwrite an existing kernel directory: {target}")
    source.rename(target)
    sync_directory(source.parent)
    sync_directory(target.parent)


def undo(root, journal):
    # A source is absent exactly when its move happened. Undo incoming moves
    # first, so that the live names are free again even after a partial exchange.
    for source, target in reversed(journal.get("kernel_moves", [])):
        original = inside(root, source)
        if not original.exists():
            _move(inside(root, target), original)


def finish(root, operation, journal):
    # Recovery needs the staging directories until the operation pointer is gone.
    if not journal["plan"].get("kernel_changes") or journal["plan"].get("keep_kernels"):
        return
    shutil.rmtree(operation / "stage", ignore_errors=True)
    for change in journal["plan"]["kernel_changes"]:
        slot = change["after"].get("slot") if journal["status"] == "succeeded" else journal["operation_id"]
        if slot:
            with suppress(OSError):
                folder = _slot(root, slot, change["name"])
                folder.rmdir()
                folder.parent.rmdir()


def backup_references(root, current, versions):
    for env, records in current.get("kernel_wheels", {}).items():
        references = [(key, inventory(a)["packages"]) for key, a in versions.items() if a["environment"] == env]
        for name, wheel in records.items():
            for version, saved in list(wheel["saved"].items()):
                users = [key for key, packages in references if packages.get(name) == version]
                yield _slot(root, saved["slot"], name), wheel["saved"], version, users


def unused_backups(root, current, retained):
    for folder, saved, version, users in backup_references(root, current, dict(enumerate(retained))):
        if not users:
            yield folder, saved, version


def prune(root, current, retained):
    """Called under the installation lock after retiring a checkpoint."""
    for folder, saved, version in unused_backups(root, current, retained):
        if folder.exists():
            shutil.rmtree(folder)
            with suppress(OSError):
                folder.parent.rmdir()
        del saved[version]
    for env in list(current.get("kernel_wheels", {})):
        if not any(active["environment"] == env for active in retained):
            del current["kernel_wheels"][env]
