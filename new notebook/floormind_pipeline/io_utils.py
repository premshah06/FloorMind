"""
File I/O utilities — dataset discovery, JSONL read/write, manifest helpers.

All functions are pure I/O; no ML or geometry logic lives here.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

# File extensions accepted as floor plan images
_IMAGE_EXTS = (".png", ".jpg", ".jpeg")

# Preferred image file names inside a plan directory, in priority order.
# F1_original.png is the highest-resolution raster; prefer it over scaled.
_PREFERRED_NAMES = [
    "F1_original.png",
    "F1_scaled.png",
    "F2_original.png",
    "F2_scaled.png",
    "original.png",
    "scaled.png",
    "floorplan.png",
    "plan.png",
]


# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------

def find_project_root(start: Optional[Path] = None) -> Path:
    """Walk up until both data/ and backend/ exist (FloorMind project root)."""
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "data").exists() and (candidate / "backend").exists():
            return candidate
    return start


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def discover_plan_dirs(
    cubicasa_dir: Path,
    preferred_subdirs: Tuple[str, ...] = (
        "high_quality",
        "high_quality_architectural",
        "colorful",
    ),
    limit: Optional[int] = None,
) -> List[Path]:
    """
    Return a list of plan directories in quality-priority order.

    high_quality and high_quality_architectural are processed before colorful
    because the colorful subset has all rooms labelled 'Undefined', making it
    useless for structured conditioning text.

    Falls back to direct children of cubicasa_dir (excluding known sub-group
    directory names) if none of the preferred subdirs exist.
    """
    plan_dirs: List[Path] = []
    seen: set = set()

    for subdir_name in preferred_subdirs:
        subdir = cubicasa_dir / subdir_name
        if not subdir.exists():
            continue
        for item in sorted(subdir.iterdir()):
            if item.is_dir() and item not in seen:
                plan_dirs.append(item)
                seen.add(item)

    # Fallback: direct children that are not the known group subdirs
    if not plan_dirs and cubicasa_dir.exists():
        known = set(preferred_subdirs)
        for item in sorted(cubicasa_dir.iterdir()):
            if item.is_dir() and item.name not in known:
                plan_dirs.append(item)

    return plan_dirs[:limit] if limit is not None else plan_dirs


def choose_image_file(plan_dir: Path) -> Optional[Path]:
    """
    Select the best available floor plan image in a plan directory.
    Prefers high-resolution originals over scaled variants.
    Returns None if no image file is found.
    """
    for name in _PREFERRED_NAMES:
        candidate = plan_dir / name
        if candidate.exists():
            return candidate
    # Generic fallback: first image by sorted name
    for ext in _IMAGE_EXTS:
        candidates = sorted(plan_dir.glob(f"*{ext}"))
        if candidates:
            return candidates[0]
    return None


# ---------------------------------------------------------------------------
# JSONL read / write
# ---------------------------------------------------------------------------

def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    """
    Write a list of dicts to a JSONL file (one JSON object per line).
    Creates parent directories if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("Wrote %d records → %s", len(records), path)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Load a JSONL file into a list of dicts.
    Skips blank lines and logs malformed lines instead of crashing.
    """
    if not path.exists():
        logger.warning("JSONL file not found: %s", path)
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping line %d in %s: %s", lineno, path.name, exc)
    return records


def load_jsonl_iter(path: Path) -> Iterator[Dict[str, Any]]:
    """
    Memory-efficient lazy JSONL reader for large files.
    Yields one dict per line; malformed lines are skipped with a warning.
    """
    if not path.exists():
        logger.warning("JSONL file not found: %s", path)
        return
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping line %d in %s: %s", lineno, path.name, exc)


# ---------------------------------------------------------------------------
# Manifest CSV helpers
# ---------------------------------------------------------------------------

def _serialise_for_csv(value: Any) -> str:
    """
    Safely serialise list/dict column values for CSV storage.

    The built-in CSV writer would store Python repr() like "['a', 'b']" which
    cannot be reliably deserialised.  We use JSON instead:
        json.loads(row["room_types"])  →  ["bedroom", "kitchen"]
    """
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value) if value is not None else ""


def deserialise_csv_field(value: str) -> Any:
    """
    Inverse of _serialise_for_csv.
    Attempts JSON parse; falls back to the raw string.
    """
    if not value:
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
