from __future__ import annotations

import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

_SUBPROCESS_TIMEOUT = 30
# Files per exiftool call when reading ratings: keeps the command line short.
_RATING_READ_BATCH = 200
_FINDER_TAGS_ATTR = "com.apple.metadata:_kMDItemUserTags"
# One decimal place, optionally negative: the model can stray a little outside 1-10.
_SCORE_TAG_RE = re.compile(r"^-?\d{1,2}\.\d$")


class MetadataError(Exception):
    """Raised when exiftool or xattr fails to write metadata."""


def check_exiftool() -> None:
    """Exit with install instructions if exiftool is not on PATH."""
    if shutil.which("exiftool") is None:
        raise SystemExit(
            "Error: exiftool is required but not installed.\n"
            "Install it with: brew install exiftool"
        )


def finder_tags_supported() -> bool:
    """Return True where Finder tags can be written (macOS with the xattr tool)."""
    return sys.platform == "darwin" and shutil.which("xattr") is not None


def _run(args: list[str], what: str) -> subprocess.CompletedProcess[str]:
    """Run a helper tool, turning hangs and launch failures into MetadataError."""
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise MetadataError(f"{what} timed out after {_SUBPROCESS_TIMEOUT}s") from exc
    except OSError as exc:
        raise MetadataError(f"{what} could not be run: {exc}") from exc


# Leading bytes -> the extension exiftool expects for that real content.
_MAGIC_EXTENSIONS: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
)
_JPEG_ALIASES = frozenset({".jpg", ".jpeg"})


def _true_extension(path: Path) -> str | None:
    """Return the extension matching the file's real content if it differs.

    Photos exports commonly name JPEG data ``*.HEIC``; exiftool refuses to
    write such files ("Not a valid HEIC").  Returns None when the name is fine.
    """
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
    except OSError:
        return None
    suffix = path.suffix.lower()
    for magic, ext in _MAGIC_EXTENSIONS:
        if head.startswith(magic):
            same = suffix == ext or (ext == ".jpg" and suffix in _JPEG_ALIASES)
            return None if same else ext
    return None


def _exiftool_write_rating(target: Path, rating: int) -> None:
    result = _run(
        ["exiftool", f"-XMP:Rating={rating}", "-overwrite_original", str(target)],
        "exiftool",
    )
    if result.returncode != 0:
        raise MetadataError(f"exiftool failed for {target}: {result.stderr.strip()}")


def write_rating(path: Path, rating: int) -> None:
    """Write XMP:Rating to the image file via exiftool.

    If the content does not match the extension (e.g. JPEG data in a .HEIC
    file), the rating is written to a temporary copy with the right extension,
    which then replaces the original, so the filename is unchanged.
    """
    true_ext = _true_extension(path)
    if true_ext is None:
        _exiftool_write_rating(path, rating)
        return
    temp = path.with_name(f".{path.stem}.rating-tmp{true_ext}")
    try:
        shutil.copyfile(path, temp)
        _exiftool_write_rating(temp, rating)
        os.replace(temp, path)
    except MetadataError as exc:
        raise MetadataError(str(exc).replace(str(temp), str(path))) from exc
    finally:
        temp.unlink(missing_ok=True)


def read_ratings(paths: Sequence[Path]) -> dict[Path, int]:
    """Return {path: XMP rating} for each path whose file carries a rating.

    Read straight from the files via exiftool, in batches, so the app needs no
    database of its own to know what has already been scored.
    """
    ratings: dict[Path, int] = {}
    for start in range(0, len(paths), _RATING_READ_BATCH):
        ratings.update(_read_ratings_batch(paths[start : start + _RATING_READ_BATCH]))
    return ratings


def _read_ratings_batch(batch: Sequence[Path]) -> dict[Path, int]:
    by_source = {str(p): p for p in batch}
    result = _run(["exiftool", "-j", "-XMP:Rating", *by_source], "exiftool")
    # exiftool exits non-zero when some files are unreadable but still reports
    # the rest, so only treat missing or unparseable output as a failure.
    if not result.stdout.strip():
        raise MetadataError(
            f"exiftool produced no output (exit {result.returncode}): "
            f"{result.stderr.strip()}"
        )
    try:
        entries = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MetadataError(f"exiftool returned unreadable output: {exc}") from exc
    return {
        by_source[entry["SourceFile"]]: int(entry["Rating"])
        for entry in entries
        if "Rating" in entry and entry.get("SourceFile") in by_source
    }


def read_finder_tags(path: Path) -> list[str]:
    """Read existing macOS Finder tags from extended attributes."""
    result = _run(["xattr", "-px", _FINDER_TAGS_ATTR, str(path)], "xattr")
    if result.returncode != 0:
        return []
    try:
        hex_str = "".join(result.stdout.split())
        parsed = plistlib.loads(bytes.fromhex(hex_str))
    except (ValueError, plistlib.InvalidFileException):
        return []
    if not isinstance(parsed, list):
        return []
    return [tag for tag in parsed if isinstance(tag, str)]


def _is_score_tag(tag: str) -> bool:
    """Return True if tag looks like a score we previously wrote (★… or N.D format)."""
    if tag.startswith("★"):
        return True
    return bool(_SCORE_TAG_RE.match(tag))


def write_score_tag(
    path: Path, score: float, existing_tags: list[str] | None = None
) -> None:
    """Write aesthetic score as a macOS Finder tag, preserving user's own tags.

    Writes a single numeric score tag (e.g. '7.3').
    Any previously written score tags are replaced; other user tags are preserved.

    Pass existing_tags (from read_finder_tags) when the tags were read before the
    file was rewritten: exiftool replaces the file via a temporary copy, which is
    not guaranteed to carry extended attributes over.
    """
    score_tag = f"{score:.1f}"

    existing = read_finder_tags(path) if existing_tags is None else existing_tags
    kept = [t for t in existing if not _is_score_tag(t)]
    tags = kept + [score_tag]

    plist_bytes = plistlib.dumps(tags, fmt=plistlib.FMT_BINARY)
    result = _run(
        ["xattr", "-wx", _FINDER_TAGS_ATTR, plist_bytes.hex(), str(path)],
        "xattr",
    )
    if result.returncode != 0:
        raise MetadataError(f"xattr failed for {path}: {result.stderr.strip()}")
