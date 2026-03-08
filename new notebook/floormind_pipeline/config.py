"""
Central configuration for the FloorMind data pipeline.

All hyperparameters, paths, and split ratios live here.
Saving the config JSON alongside every pipeline run ensures full reproducibility.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Project root discovery
# ---------------------------------------------------------------------------

def _find_project_root(start: Optional[Path] = None) -> Path:
    """Walk up the directory tree until we find the FloorMind project root."""
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "data").exists() and (candidate / "backend").exists():
            return candidate
    return start


PROJECT_ROOT: Path = _find_project_root()


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """
    Single source of truth for every tunable setting in the pipeline.

    Serialise to / deserialise from JSON so each run is fully reproducible:
        cfg = PipelineConfig()
        cfg.save()                    # writes data/processed/pipeline_config.json
        cfg2 = PipelineConfig.load(path)
    """

    # ---- Paths ---------------------------------------------------------------
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    cubicasa_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "cubicasa5k")
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    processed_images_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed" / "images"
    )
    json_specs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed" / "json_specs"
    )

    # ---- Image preprocessing -------------------------------------------------
    target_size: Tuple[int, int] = (512, 512)
    pad_color: Tuple[int, int, int] = (255, 255, 255)   # white background
    skip_existing: bool = True                           # resume interrupted runs

    # ---- Dataset filtering ---------------------------------------------------
    # Process high_quality first so any subset limit hits labelled rooms first.
    preferred_subdirs: Tuple[str, ...] = (
        "high_quality",
        "high_quality_architectural",
        "colorful",
    )
    min_named_rooms: int = 1          # plans with fewer named rooms are dropped
    min_room_count: int = 2           # minimum total rooms (including undefined)
    max_room_count: int = 40          # sanity cap; very large plans are outliers

    # ---- Dataset splits ------------------------------------------------------
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    random_seed: int = 42

    # ---- Graph / adjacency ---------------------------------------------------
    # Threshold for linking a door to its two adjacent rooms.
    # Expressed as a multiplier of sqrt(avg_room_area / pi)  (avg room radius).
    door_adjacency_radius_factor: float = 2.5

    # ---- Logging -------------------------------------------------------------
    log_level: str = "INFO"
    log_file: Optional[Path] = None   # None → console only

    # ---- Derived paths (read-only properties) --------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / "preprocessing_manifest.csv"

    @property
    def jsonl_path(self) -> Path:
        return self.json_specs_dir / "floorplan_specs.jsonl"

    @property
    def train_jsonl_path(self) -> Path:
        return self.json_specs_dir / "train_specs.jsonl"

    @property
    def val_jsonl_path(self) -> Path:
        return self.json_specs_dir / "val_specs.jsonl"

    @property
    def test_jsonl_path(self) -> Path:
        return self.json_specs_dir / "test_specs.jsonl"

    @property
    def config_snapshot_path(self) -> Path:
        return self.processed_dir / "pipeline_config.json"

    # ---- Lifecycle -----------------------------------------------------------
    def __post_init__(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.6f}"
            )

    def ensure_dirs(self) -> None:
        """Create all output directories."""
        for d in [
            self.processed_dir,
            self.processed_images_dir,
            self.json_specs_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    def save(self, path: Optional[Path] = None) -> None:
        """Serialise config to JSON for reproducibility."""
        out = path or self.config_snapshot_path
        out.parent.mkdir(parents=True, exist_ok=True)

        def _serialise(v):
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, tuple):
                return list(v)
            return v

        data = {k: _serialise(v) for k, v in asdict(self).items()}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logging.getLogger(__name__).info("Config snapshot saved → %s", out)

    @classmethod
    def load(cls, path: Path) -> "PipelineConfig":
        """Restore a previously saved config."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        path_keys = {
            "project_root", "cubicasa_dir", "processed_dir",
            "processed_images_dir", "json_specs_dir", "log_file",
        }
        for key in path_keys:
            if key in data and data[key] is not None:
                data[key] = Path(data[key])
        for key in ("target_size", "pad_color", "preferred_subdirs"):
            if key in data and isinstance(data[key], list):
                data[key] = tuple(data[key])
        return cls(**data)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(cfg: PipelineConfig, logger_name: str = "floormind") -> logging.Logger:
    """
    Configure a logger that writes to stdout and optionally to a rotating file.
    Call once per notebook session.
    """
    level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    fmt = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.handlers.clear()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Optional file handler (rotating, 10 MB × 3 backups)
    if cfg.log_file:
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            cfg.log_file, maxBytes=10 * 1024 * 1024, backupCount=3,
            encoding="utf-8",
        )
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger
