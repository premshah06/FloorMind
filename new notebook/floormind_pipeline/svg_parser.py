"""
CubiCasa5K SVG annotation parser.

CubiCasa annotates floor plans as SVG files (model.svg), NOT JSON.
Every plan directory contains exactly:
    F1_original.png   — rasterised floor plan image
    F1_scaled.png     — scaled version
    model.svg         — vector annotation with room polygons and furniture

SVG structure (simplified):
    <svg width="W" height="H">
      <g class="Model v1-1">
        <g class="Floor">
          <g class="Floorplan Floor-1">
            <g class="Space Bedroom">          ← room space
              <polygon points="x1,y1 x2,y2 …"/>
              …
            </g>
            <g class="Wall External">          ← external wall
              <polygon …/>
              <g id="Door" class="Door …">    ← door opening
                <polygon points="…"/>
              </g>
            </g>
            <g class="FixedFurniture Toilet">  ← furniture (ignored here)
            </g>
          </g>
        </g>
      </g>
    </svg>

Room adjacency is derived from door positions: for each door polygon,
the two nearest room centroids are considered connected.
"""
from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .geometry import (
    centroid_of_points,
    euclidean,
    parse_svg_points_string,
    polygon_area,
    polygon_centroid,
    polygon_to_bbox,
    scale_points,
)

logger = logging.getLogger(__name__)

# SVG XML namespace prefix used in all element tags after parsing.
_NS = "{http://www.w3.org/2000/svg}"

# ---------------------------------------------------------------------------
# Room-type vocabulary
# ---------------------------------------------------------------------------
# Keys are the CamelCase tokens extracted from SVG class attributes
# after stripping the leading "Space " prefix and joining multi-word types.
# e.g.  class="Space Bath Shower"  →  key "BathShower"  →  value "bathroom"
#
# This is the single canonical mapping for the entire pipeline.
# Notebooks 01, 02, 03 all import from here — no more divergent ROOM_ALIASES.
ROOM_TYPE_MAP: Dict[str, str] = {
    # Sleeping
    "Bedroom": "bedroom",
    # Bathrooms
    "Bath": "bathroom",
    "BathShower": "bathroom",
    # Living / social
    "LivingRoom": "living_room",
    "DenFireplace": "living_room",
    "Dining": "dining_room",
    # Kitchen variants
    "Kitchen": "kitchen",
    "KitchenKitchenette": "kitchen",
    "KitchenOpen": "kitchen",          # open-plan; still functionally a kitchen
    # Entry / circulation
    "Entry": "hallway",
    "EntryLobby": "hallway",
    "DraughtLobby": "hallway",
    # Storage
    "Storage": "storage",
    "ClosetWalkIn": "storage",
    "DressingRoom": "storage",
    "Alcove": "storage",
    # Work
    "Office": "office",
    # Utility
    "TechnicalRoom": "utility",
    "UtilityLaundry": "utility",
    # Outdoor / exterior
    "Outdoor": "outdoor",
    "OutdoorBalcony": "balcony",
    "OutdoorTerrace": "balcony",
    "OutdoorPorch": "balcony",
    "OutdoorGarden": "outdoor",
    "OutdoorCoveredArea": "balcony",
    # Other
    "Sauna": "sauna",
    "Garage": "garage",
    "CarPort": "garage",
    "Room": "room",                    # generic room without specific label
    # Unknown / unlabelled
    "UserDefined": "unknown",
    "Undefined": "undefined",
}


def _cls_to_room_type(cls: str) -> str:
    """
    Convert an SVG class string → canonical room type string.

    Examples:
        "Space Bedroom"        → "bedroom"
        "Space Bath Shower"    → "bathroom"
        "Space Outdoor Balcony"→ "balcony"
        "Space Undefined"      → "undefined"
    """
    # Strip "Space " prefix, then join remaining words as CamelCase key.
    raw = cls.replace("Space", "", 1).strip()
    key = "".join(word.capitalize() for word in raw.split())
    return ROOM_TYPE_MAP.get(key, "unknown")


def _first_polygon_points(element: ET.Element) -> List[Tuple[float, float]]:
    """
    Return points from the first <polygon> that is a direct child of element.
    Returns [] if no polygon child exists.
    """
    for child in element:
        tag_local = child.tag.replace(_NS, "")
        if tag_local == "polygon":
            return parse_svg_points_string(child.attrib.get("points", ""))
    return []


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def parse_svg_annotation(
    svg_path: Path,
    scale: float = 1.0,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    door_radius_factor: float = 2.5,
) -> Dict[str, Any]:
    """
    Parse a CubiCasa model.svg file into a structured annotation dict.

    Parameters
    ----------
    svg_path : Path
        Path to model.svg.
    scale : float
        Scale factor from resize_with_padding (image coord → 512×512 space).
    x_offset, y_offset : float
        Pixel offsets from resize_with_padding (centred padding offsets).
    door_radius_factor : float
        Controls the radius used to associate a door with its two rooms.
        Larger values tolerate bigger room centroids farther from the door.

    Returns
    -------
    dict with keys:
        canvas   : {"width": float, "height": float}  — SVG viewport
        rooms    : list of room dicts (see below)
        edges    : list of {"source", "target", "relation"} dicts
        door_count : int
    """
    try:
        tree = ET.parse(svg_path)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed SVG at {svg_path}: {exc}") from exc

    root = tree.getroot()

    canvas_w = float(root.attrib.get("width", 0.0))
    canvas_h = float(root.attrib.get("height", 0.0))

    rooms: List[Dict[str, Any]] = []
    door_pts_list: List[List[Tuple[float, float]]] = []
    room_idx = 0

    # Single pass: collect Space groups and Door groups.
    for g in root.iter(f"{_NS}g"):
        cls = g.attrib.get("class", "")
        gid = g.attrib.get("id", "")

        if cls.startswith("Space "):
            # ---- Room polygon ----
            room_type = _cls_to_room_type(cls)
            raw_pts = _first_polygon_points(g)
            if not raw_pts:
                continue

            pts = (
                scale_points(raw_pts, scale, x_offset, y_offset)
                if (scale != 1.0 or x_offset != 0.0 or y_offset != 0.0)
                else raw_pts
            )

            rooms.append({
                "room_id": f"room_{room_idx:03d}",
                "room_type": room_type,
                "polygon": [{"x": float(x), "y": float(y)} for x, y in pts],
                "bbox": polygon_to_bbox(pts),
                "centroid": polygon_centroid(pts),
                "area_pixels": polygon_area(pts),
            })
            room_idx += 1

        elif gid == "Door" or (cls and "Door" in cls.split()):
            # ---- Door polygon — used to derive adjacency ----
            raw_pts = _first_polygon_points(g)
            if raw_pts:
                pts = (
                    scale_points(raw_pts, scale, x_offset, y_offset)
                    if (scale != 1.0 or x_offset != 0.0 or y_offset != 0.0)
                    else raw_pts
                )
                door_pts_list.append(pts)

    edges = _derive_edges_from_doors(rooms, door_pts_list, door_radius_factor)

    return {
        "canvas": {
            "width": canvas_w * scale if scale != 1.0 else canvas_w,
            "height": canvas_h * scale if scale != 1.0 else canvas_h,
        },
        "rooms": rooms,
        "edges": edges,
        "door_count": len(door_pts_list),
    }


# ---------------------------------------------------------------------------
# Door-based adjacency derivation
# ---------------------------------------------------------------------------

def _derive_edges_from_doors(
    rooms: List[Dict[str, Any]],
    door_pts_list: List[List[Tuple[float, float]]],
    radius_factor: float = 2.5,
) -> List[Dict[str, Any]]:
    """
    For each door polygon, find the two rooms it most plausibly connects.

    Algorithm:
    1. Compute the door polygon centroid (dc).
    2. Compute distances from dc to every room centroid.
    3. Accept rooms within an adaptive threshold (radius_factor × avg_room_radius).
       If fewer than 2 rooms are within threshold, fall back to the 2 nearest.
    4. Additionally verify that dc lies roughly *between* the two room centroids
       (projection onto the room-to-room vector is in [−0.3, 1.3]) to reject
       cases where both candidates are on the same side of the wall (exterior doors).

    No external geometry library required.
    """
    if not rooms or not door_pts_list:
        return []

    # Pre-build centroid lookup
    room_centroids: List[Optional[Tuple[float, float]]] = []
    total_area = 0.0
    valid_count = 0
    for room in rooms:
        c = room.get("centroid")
        if c:
            room_centroids.append((c["x"], c["y"]))
            total_area += room.get("area_pixels", 0.0)
            valid_count += 1
        else:
            room_centroids.append(None)

    if valid_count < 2:
        return []

    avg_area = total_area / valid_count
    # Adaptive threshold: radius_factor × average room radius
    threshold = math.sqrt(avg_area / math.pi) * radius_factor

    edges: List[Dict[str, Any]] = []
    seen_pairs: set = set()

    for door_pts in door_pts_list:
        dc = centroid_of_points(door_pts)
        if dc is None:
            continue
        dx, dy = dc

        # Distances from door centroid to every room centroid
        dist_list: List[Tuple[float, int]] = []
        for idx, rc in enumerate(room_centroids):
            if rc is None:
                continue
            dist_list.append((euclidean(dc, rc), idx))
        dist_list.sort()

        # Candidates within threshold; fall back to global 2-nearest
        within = [(d, i) for d, i in dist_list if d <= threshold]
        candidates = within if len(within) >= 2 else dist_list[:2]

        if len(candidates) < 2:
            continue

        _, idx_a = candidates[0]
        _, idx_b = candidates[1]
        rc_a = room_centroids[idx_a]
        rc_b = room_centroids[idx_b]

        # "Between" check: door centroid should lie along the segment a→b.
        # Projection t of dc onto vector a→b; valid range is roughly [−0.3, 1.3].
        ax, ay = rc_a
        bx, by = rc_b
        ab_sq = (bx - ax) ** 2 + (by - ay) ** 2
        if ab_sq > 1e-6:
            t = ((dx - ax) * (bx - ax) + (dy - ay) * (by - ay)) / ab_sq
            if not (-0.30 <= t <= 1.30):
                # Door is not between these two rooms; likely an exterior door.
                continue

        rid_a = rooms[idx_a]["room_id"]
        rid_b = rooms[idx_b]["room_id"]
        if rid_a == rid_b:
            continue

        pair = tuple(sorted([rid_a, rid_b]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            edges.append({
                "source": pair[0],
                "target": pair[1],
                "relation": "door_connected",
            })

    return edges


# ---------------------------------------------------------------------------
# Plan-level quality filter
# ---------------------------------------------------------------------------

def is_plan_usable(
    annotation: Dict[str, Any],
    min_named_rooms: int = 1,
    min_total_rooms: int = 2,
    max_total_rooms: int = 40,
) -> Tuple[bool, str]:
    """
    Decide whether a parsed annotation is useful for training.

    Returns
    -------
    (usable: bool, reason: str)
        reason is "" when usable, otherwise a short diagnostic string.
    """
    rooms = annotation.get("rooms", [])
    total = len(rooms)

    if total < min_total_rooms:
        return False, f"too_few_rooms({total})"
    if total > max_total_rooms:
        return False, f"too_many_rooms({total})"

    named = sum(
        1 for r in rooms
        if r["room_type"] not in ("undefined", "unknown")
    )
    if named < min_named_rooms:
        return False, f"all_undefined({total}_rooms)"

    return True, ""
