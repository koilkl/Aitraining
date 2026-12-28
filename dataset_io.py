from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
COMMON_SPLIT_NAMES = {
    "train",
    "training",
    "val",
    "valid",
    "validation",
    "test",
    "testing",
}

# ── Project types ───────────────────────────────────────────────────────
# The ONE place a project type is named.  Everything downstream (session
# config, train config, .tmproj manifest, sample transform dispatch) carries
# this string rather than a boolean or a parallel code path, so adding a
# project type never means forking the persistence or training lifecycle.
PROJECT_TYPE_IMAGE = "image"
PROJECT_TYPE_OCR = "ocr"
# Road signs: a 3-character label read as a SEQUENCE.  Same glyph front-end
# and the same per-character training set as OCR — what differs is that one
# frame holds several glyphs, so the preview splits it and runs the model
# once per slot.  The type exists (rather than a flag on the OCR project)
# because the two answer different questions: OCR reads whatever character
# is in the crop, sign_ocr asks whether the sign in view is the trained one.
PROJECT_TYPE_SIGN_OCR = "sign_ocr"
# The classified-import page is an image-project variant, not a third
# pipeline: it produces the same workspace and trains with the same code.
PROJECT_TYPE_CLASSIFIED_IMPORT = "image_classified_import"

KNOWN_PROJECT_TYPES = (
    PROJECT_TYPE_IMAGE,
    PROJECT_TYPE_OCR,
    PROJECT_TYPE_SIGN_OCR,
    PROJECT_TYPE_CLASSIFIED_IMPORT,
)

# The types that share the character pipeline — a 28x28 glyph per class,
# the integer-exact ocr_preprocess front-end, and (on export) the OCR
# device sketch.  Membership is the whole test: anything that must behave
# one way for "a project whose classes are characters" rather than for one
# specific project type asks this instead of comparing to a single string,
# so the third such type cannot be added and silently miss half the
# dispatch sites.  (It already nearly happened: the sample dispatch and the
# export's device-sketch choice are in two different modules.)
GLYPH_PROJECT_TYPES = (PROJECT_TYPE_OCR, PROJECT_TYPE_SIGN_OCR)

# Model input size per project type.  The image project's 96 is the default
# in TrainConfig/SessionConfig; the glyph projects work on 28x28 characters
# and reuse the SAME img_size plumbing rather than introducing a second size
# concept.
DEFAULT_IMG_SIZE_BY_PROJECT = {
    PROJECT_TYPE_IMAGE: 96,
    PROJECT_TYPE_CLASSIFIED_IMPORT: 96,
    PROJECT_TYPE_OCR: 28,
    PROJECT_TYPE_SIGN_OCR: 28,
}


def is_glyph_project(project_type: object) -> bool:
    """True for the projects whose samples are 28x28 character glyphs."""
    return str(project_type or "").strip().lower() in GLYPH_PROJECT_TYPES

# ── .tmproj format header ───────────────────────────────────────────────
# Also the ONE place these are named: the writer (record_controller
# ._project_save) and every reader (the open path, the Start Page's file
# picker) import them from here, so "which version is this file?" can never
# be answered differently in two places.
#
# The magic string exists because a .tmproj is a ZIP: without it, a reader
# handed the wrong kind of archive (a bare dataset zip, a renamed directory)
# would fail somewhere deep in the extraction instead of at the door.  It is
# stored under "_magic" — leading underscore, like every other metadata key
# the format reserves — so it cannot collide with a project folder name.
PROJECT_MAGIC = "TFLITE_TRAINER_PROJ"
# Bumped when the archive's LAYOUT or the set of required state changes.
# 1.0 -> 2.0: the manifest gained the magic + header, and train_cfg became a
# complete TrainConfig snapshot rather than the 12-field subset v1 wrote.
PROJECT_FORMAT_VERSION = "2.0"
# What a file with no header at all is assumed to be.  Every archive written
# before this header existed is readable — but only because the load path
# treats a missing key as "keep the smart default", never as an error.
PROJECT_FORMAT_LEGACY = "1.0"


def project_header(project_type: object) -> Dict[str, object]:
    """The metadata header stamped at the root of a saved project.

    Written to BOTH the manifest and the project-state JSON, so each half of
    the archive identifies itself: a reader that only has the state file
    (a future import tool, a bug report pasted from disk) can still tell what
    it is holding and whether it predates the complete-train_cfg snapshot.
    """
    return {
        "_magic": PROJECT_MAGIC,
        "version": PROJECT_FORMAT_VERSION,
        "project_type": str(project_type or PROJECT_TYPE_IMAGE).strip().lower(),
    }


def read_project_header(manifest: object) -> Dict[str, object]:
    """Classify a manifest/state dict by its header.

    Returns the magic, the version, and `legacy` — True when the file carries
    no magic, i.e. it was written before this header existed or by something
    that is not this app.  Callers use `legacy` to decide how much to trust
    the rest of the payload, not to reject it: an unreadable-by-default
    format would strand every project a user already saved.
    """
    src = manifest if isinstance(manifest, dict) else {}
    magic = str(src.get("_magic") or "").strip()
    version = str(src.get("version") or "").strip() or PROJECT_FORMAT_LEGACY
    return {
        "magic": magic,
        "version": version,
        "known": magic == PROJECT_MAGIC,
        "legacy": magic != PROJECT_MAGIC,
    }


def default_img_size(project_type: object) -> int:
    """Model input side for a project type (falls back to the image project)."""
    key = str(project_type or PROJECT_TYPE_IMAGE).strip().lower()
    return int(DEFAULT_IMG_SIZE_BY_PROJECT.get(key, 96))


# ── App data directory ──────────────────────────────────────────────────
# Lives here, not in app.py, because the training worker and the EMNIST
# cache also need it and neither may import streamlit.  app.py and
# desktop_launcher.py resolve through this function so there is exactly one
# definition of "where the app keeps its files".
APP_NAME = "TFLiteTraining"


def app_data_dir() -> Path:
    """Writable per-user app data dir (env override, else platform default).

    Falls through to the temp dir if the preferred location cannot be
    written, so a sandboxed or read-only home does not make the app
    unusable — it just makes it forgetful.
    """
    import os
    import sys
    import tempfile

    candidates: List[Path] = []
    env_override = os.getenv("TFLITE_TRAINING_DATA_DIR")
    if env_override:
        candidates.append(Path(env_override).expanduser().resolve())
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
        candidates.append((base / APP_NAME).resolve())
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        candidates.append((base / APP_NAME).resolve())
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
        candidates.append((base / APP_NAME).resolve())
    candidates.append((Path(tempfile.gettempdir()) / APP_NAME).resolve())

    last_err: Optional[Exception] = None
    for candidate in candidates:
        try:
            (candidate / "workspace").mkdir(parents=True, exist_ok=True)
            (candidate / "datasets").mkdir(parents=True, exist_ok=True)
            # A UNIQUE probe file: the old shared `workspace/_probe_dir`
            # raced whenever two request threads (or the startup GC) resolved
            # app_data_dir() at once, and a lost race made the resolver fall
            # through to the developer's real profile.
            probe = candidate / f".write_test_{os.getpid()}_{uuid.uuid4().hex}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to prepare app data dir. Last error: {last_err}")


@dataclass(frozen=True)
class ImportedData:
    root_dir: Path
    classified: bool
    images: List[Path]
    class_to_images: Dict[str, List[Path]]


# ── Import safety: symlinks, hidden/system junk, quotas ─────────────────
# A classified folder is untrusted input.  These helpers are the single
# gatekeeper for every scan/copy in this module: no symlink is ever followed,
# OS junk never counts as a sample, and runaway trees are measured before a
# byte is copied.
_SYSTEM_JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
_SYSTEM_JUNK_DIRS = {"__macosx"}

# Soft quota: above either limit the caller must ask for explicit consent.
IMPORT_MAX_FILES = 5000
IMPORT_MAX_BYTES = 2 * 1024 ** 3  # 2 GB
# Hard ceiling: abort the scan immediately, without walking the whole tree.
IMPORT_HARD_MAX_FILES = 50000
IMPORT_HARD_MAX_BYTES = 10 * 1024 ** 3  # 10 GB


def _is_junk_name(name: str) -> bool:
    return str(name or "").strip().lower() in _SYSTEM_JUNK_NAMES


def _visible_dir(name: str, show_hidden: bool) -> bool:
    low = str(name or "").strip().lower()
    if low in _SYSTEM_JUNK_DIRS:
        return False
    # `.tmproj` is a file, never a directory; dot-directories are hidden.
    return bool(show_hidden) or not str(name).startswith(".")


def is_image_file(path: Path, show_hidden: bool = False) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
    except OSError:
        return False
    name = path.name
    if _is_junk_name(name):
        return False
    if not show_hidden and name.startswith("."):
        return False
    return path.suffix.lower() in IMAGE_EXTS


def _iter_walk_files(root_dir: Path, show_hidden: bool = False):
    """Yield files with followlinks=False and hidden/symlink pruning applied."""
    root = Path(root_dir)
    try:
        if root.is_symlink():
            return
    except OSError:
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        keep: List[str] = []
        for name in dirnames:
            child = base / name
            try:
                if child.is_symlink():
                    continue
            except OSError:
                continue
            if _visible_dir(name, show_hidden):
                keep.append(name)
        dirnames[:] = sorted(keep)
        for name in filenames:
            yield base / name


def _iter_image_files(root_dir: Path, show_hidden: bool = False) -> List[Path]:
    return sorted(
        p for p in _iter_walk_files(root_dir, show_hidden)
        if is_image_file(p, show_hidden)
    )


def scan_images(root_dir: Path, show_hidden: bool = False) -> List[Path]:
    if not Path(root_dir).is_dir():
        return []
    return _iter_image_files(root_dir, show_hidden)


def pre_scan_import_tree(root_dir: Path, show_hidden: bool = False) -> Dict[str, object]:
    """Measure an import source before copying anything.

    Counts eligible image files and their bytes (the soft 5,000 / 2 GB quota),
    while hard-aborting at 50,000 files or 10 GB scanned so a runaway tree
    (a symlinked system root, an Xcode cache) fails in milliseconds.
    """
    root = Path(root_dir)
    file_count = 0
    total_bytes = 0
    image_bytes = 0
    scanned = 0
    try:
        if root.is_symlink():
            return {"file_count": 0, "total_bytes": 0, "truncated": False, "hard_limit": True}
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(dirpath)
            dirnames[:] = sorted(
                name for name in dirnames
                if not (base / name).is_symlink() and _visible_dir(name, show_hidden)
            )
            for name in filenames:
                scanned += 1
                candidate = base / name
                try:
                    if candidate.is_symlink():
                        continue
                    size = candidate.stat().st_size
                except OSError:
                    continue
                total_bytes += int(size)
                if is_image_file(candidate, show_hidden):
                    file_count += 1
                    image_bytes += int(size)
                if scanned >= IMPORT_HARD_MAX_FILES or total_bytes >= IMPORT_HARD_MAX_BYTES:
                    return {
                        "file_count": int(file_count),
                        "total_bytes": int(image_bytes),
                        "truncated": True,
                        "hard_limit": True,
                    }
    except OSError:
        pass
    return {
        "file_count": int(file_count),
        "total_bytes": int(image_bytes),
        "truncated": False,
        "hard_limit": False,
    }


def _fs_safe_rmtree(path: Path) -> None:
    """Remove a tree even when files were written read-only.

    `shutil.rmtree` alone leaves `Errno 66: Directory not empty` behind on
    chmod-000 leftovers; fixing the mode before each unlink makes cleanup
    deterministic. Never follows symlinks (they are unlinked, not traversed).
    """
    target = Path(path)
    if not target.exists() and not target.is_symlink():
        return

    def _on_error(func, failed_path, _exc_info=None):
        try:
            os.chmod(failed_path, 0o700)
        except Exception:
            pass
        try:
            func(failed_path)
        except Exception:
            pass

    try:
        if hasattr(shutil, "rmtree") and os.name != "nt" and hasattr(os, "chmod"):
            shutil.rmtree(target, onerror=_on_error)
        else:
            shutil.rmtree(target, ignore_errors=True)
    except Exception:
        shutil.rmtree(target, ignore_errors=True)


def ensure_empty_dir(dir_path: Path) -> None:
    dir_path = Path(dir_path)
    if dir_path.exists() or dir_path.is_symlink():
        _fs_safe_rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)


def _staging_sibling(dest_dir: Path) -> Path:
    dest = Path(dest_dir)
    return dest.parent / f"import.tmp-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:6]}"


def _atomic_replace_dir(staging: Path, dest_dir: Path) -> None:
    """Swap a fully built staging tree into place with os.replace().

    The previous destination (if any) is moved aside first and restored if the
    swap fails, then deleted with the permission-fixing cleanup.
    """
    staging = Path(staging)
    dest = Path(dest_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    backup: Optional[Path] = None
    if dest.exists() or dest.is_symlink():
        backup = dest.parent / f"{dest.name}.old-{os.getpid()}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        os.replace(dest, backup)
    try:
        os.replace(staging, dest)
    except Exception:
        if backup is not None and not dest.exists():
            try:
                os.replace(backup, dest)
            except Exception:
                pass
        raise
    if backup is not None:
        _fs_safe_rmtree(backup)


def _prune_system_junk(root: Path) -> None:
    """Drop OS archive junk that must never reach a dataset or workspace."""
    base_root = Path(root)
    for dirpath, dirnames, filenames in os.walk(base_root, followlinks=False):
        base = Path(dirpath)
        junk_dirs = [name for name in dirnames if name.strip().lower() in _SYSTEM_JUNK_DIRS]
        for name in junk_dirs:
            _fs_safe_rmtree(base / name)
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in junk_dirs and not (base / name).is_symlink()
        )
        for name in filenames:
            hidden = name.startswith(".") and not name.lower().endswith(".tmproj")
            if _is_junk_name(name) or hidden:
                try:
                    (base / name).unlink(missing_ok=True)
                except OSError:
                    pass


def _materialize_table(dest_dir: Path, writer) -> Path:
    """Build `dest_dir` in a transactional sibling, then swap it in."""
    dest = Path(dest_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_sibling(dest)
    _fs_safe_rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)
    try:
        writer(staging)
        _prune_system_junk(staging)
        _atomic_replace_dir(staging, dest)
    except Exception:
        _fs_safe_rmtree(staging)
        raise
    return dest


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    dest_dir = dest_dir.resolve()
    for member in zf.infolist():
        member_path = Path(member.filename)
        if member_path.is_absolute():
            raise ValueError(f"Illegal absolute path in zip: {member.filename}")
        if ".." in member_path.parts:
            raise ValueError(f"Illegal parent traversal in zip: {member.filename}")
        target_path = (dest_dir / member_path).resolve()
        if dest_dir not in target_path.parents and target_path != dest_dir:
            raise ValueError(f"Illegal path in zip: {member.filename}")
    zf.extractall(dest_dir)


def materialize_zip_file(zip_path: Path, dest_dir: Path) -> Path:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(str(zip_path))

    def _write(staging: Path) -> None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            _safe_extract_zip(zf, staging)

    return _materialize_table(Path(dest_dir), _write)


def materialize_zip_bytes(zip_bytes: bytes, dest_dir: Path) -> Path:
    def _write(staging: Path) -> None:
        zip_file_path = staging / "__upload__.zip"
        zip_file_path.write_bytes(zip_bytes)
        try:
            with zipfile.ZipFile(zip_file_path, "r") as zf:
                _safe_extract_zip(zf, staging)
        finally:
            zip_file_path.unlink(missing_ok=True)

    return _materialize_table(Path(dest_dir), _write)


def materialize_files(files: Sequence[Tuple[str, bytes]], dest_dir: Path) -> Path:
    def _write(staging: Path) -> None:
        for name, data in files:
            safe_name = Path(str(name)).name
            if not safe_name or safe_name in {".", ".."}:
                continue
            (staging / safe_name).write_bytes(data)

    return _materialize_table(Path(dest_dir), _write)


def _infer_class_to_images_by_subdirs(root_dir: Path, *, show_hidden: bool = False) -> Dict[str, List[Path]]:
    class_to_images: Dict[str, List[Path]] = {}
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return class_to_images
    for child in sorted(root_dir.iterdir()):
        try:
            if child.is_symlink() or not child.is_dir() or not _visible_dir(child.name, show_hidden):
                continue
        except OSError:
            continue
        imgs = _iter_image_files(child, show_hidden)
        if imgs:
            class_to_images[child.name] = imgs
    return class_to_images


def _infer_class_to_images_by_split_dirs(root_dir: Path, *, show_hidden: bool = False) -> Dict[str, List[Path]]:
    class_to_images: Dict[str, List[Path]] = {}
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return class_to_images

    split_dirs = []
    for p in sorted(root_dir.iterdir()):
        try:
            if p.is_symlink() or not p.is_dir():
                continue
        except OSError:
            continue
        if p.name.strip().lower() in COMMON_SPLIT_NAMES and _visible_dir(p.name, show_hidden):
            split_dirs.append(p)
    for split_dir in split_dirs:
        for child in sorted(split_dir.iterdir()):
            try:
                if child.is_symlink() or not child.is_dir() or not _visible_dir(child.name, show_hidden):
                    continue
            except OSError:
                continue
            imgs = _iter_image_files(child, show_hidden)
            if not imgs:
                continue
            existing = class_to_images.setdefault(child.name, [])
            existing.extend(imgs)

    return {name: sorted(images) for name, images in class_to_images.items() if images}


def _infer_class_to_images_by_nested_split_dirs(root_dir: Path, *, show_hidden: bool = False) -> Dict[str, List[Path]]:
    class_to_images: Dict[str, List[Path]] = {}
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return class_to_images

    for dirpath, dirnames, _filenames in os.walk(root_dir, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            name for name in dirnames
            if not (base / name).is_symlink() and _visible_dir(name, show_hidden)
        )
        if base.parent.name.strip().lower() not in COMMON_SPLIT_NAMES:
            continue
        if not _visible_dir(base.name, show_hidden):
            continue
        imgs = _iter_image_files(base, show_hidden)
        if not imgs:
            continue
        existing = class_to_images.setdefault(base.name, [])
        existing.extend(imgs)

    return {name: sorted(images) for name, images in class_to_images.items() if images}


def infer_imported_data(root_dir: Path, *, show_hidden: bool = False) -> ImportedData:
    root_dir = Path(root_dir).resolve()
    all_images = scan_images(root_dir, show_hidden)
    class_to_images = _infer_class_to_images_by_subdirs(root_dir, show_hidden=show_hidden)
    if len(class_to_images) < 2:
        split_class_map = _infer_class_to_images_by_split_dirs(root_dir, show_hidden=show_hidden)
        if len(split_class_map) >= 2:
            class_to_images = split_class_map
    if len(class_to_images) < 2:
        nested_split_map = _infer_class_to_images_by_nested_split_dirs(root_dir, show_hidden=show_hidden)
        if len(nested_split_map) >= 2:
            class_to_images = nested_split_map
    root_level_images = sorted([
        p for p in root_dir.iterdir()
        if is_image_file(p, show_hidden)
    ])
    classified = bool(class_to_images) and len(root_level_images) == 0
    if classified:
        images: List[Path] = []
        for imgs in class_to_images.values():
            images.extend(imgs)
        images = sorted(images)
    else:
        class_to_images = {}
        images = all_images
    return ImportedData(
        root_dir=root_dir,
        classified=classified,
        images=images,
        class_to_images=class_to_images,
    )


def sanitize_class_name(name: str) -> str:
    n = name.strip()
    n = re.sub(r"[\s]+", " ", n)
    n = re.sub(r'[\\/:"*?<>|]+', "_", n)
    n = n.strip(" .")
    return n or "class"


def export_labels(labels: List[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    (out_dir / "labels.json").write_text(
        json.dumps({"labels": labels}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def export_classified_dataset(
    class_to_images: Dict[str, List[Path]],
    class_rename: Optional[Dict[str, str]],
    out_dir: Path,
) -> Path:
    dest = Path(out_dir)

    def _write(staging: Path) -> None:
        labels: List[str] = []
        for class_name, images in class_to_images.items():
            new_name = class_rename.get(class_name, class_name) if class_rename else class_name
            new_name = sanitize_class_name(new_name)
            if new_name in labels:
                raise ValueError(f"Duplicated class name after rename: {new_name}")
            labels.append(new_name)
            target_class_dir = staging / new_name
            target_class_dir.mkdir(parents=True, exist_ok=True)
            written = 0
            for src in images:
                src = Path(src)
                try:
                    if src.is_symlink() or not src.is_file():
                        continue
                except OSError:
                    continue
                dst = target_class_dir / f"{written:06d}{src.suffix.lower()}"
                shutil.copy2(src, dst)
                written += 1
        export_labels(labels, staging)

    return _materialize_table(dest, _write)


def export_from_assignments(
    images: Sequence[Path],
    assignments: Sequence[Optional[str]],
    out_dir: Path,
    require_all_assigned: bool = True,
) -> Path:
    if len(images) != len(assignments):
        raise ValueError("images and assignments length mismatch")

    class_names: List[str] = []
    for a in assignments:
        if a is None:
            continue
        c = sanitize_class_name(a)
        if c not in class_names:
            class_names.append(c)

    if not class_names:
        raise ValueError("No class names provided")

    dest = Path(out_dir)

    def _write(staging: Path) -> None:
        for class_name in class_names:
            (staging / class_name).mkdir(parents=True, exist_ok=True)

        per_class_idx: Dict[str, int] = {c: 0 for c in class_names}
        for src, a in zip(images, assignments):
            if a is None:
                if require_all_assigned:
                    raise ValueError("Found unassigned image")
                continue
            class_name = sanitize_class_name(a)
            if class_name not in per_class_idx:
                raise ValueError(f"Unknown class: {class_name}")
            src = Path(src)
            try:
                if src.is_symlink() or not src.is_file():
                    continue
            except OSError:
                continue
            idx = per_class_idx[class_name]
            per_class_idx[class_name] = idx + 1
            dst = staging / class_name / f"{idx:06d}{src.suffix.lower()}"
            shutil.copy2(src, dst)

        export_labels(class_names, staging)

    return _materialize_table(dest, _write)


def new_output_dir(base_dir: Path, prefix: str = "dataset") -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return base_dir / f"{prefix}_{ts}"
