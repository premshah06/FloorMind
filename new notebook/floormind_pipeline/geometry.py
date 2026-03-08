"""
Pure geometric utility functions — no I/O, no ML dependencies.

All functions operate on List[Tuple[float, float]] polygon representations.
The canonical polygon format is a list of (x, y) vertex tuples in order
(either CW or CCW; all functions handle both).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_svg_points_string(s: str) -> List[Point]:
    """
    Parse an SVG <polygon points="x1,y1 x2,y2 ..."> attribute value.

    Handles both space-separated and mixed whitespace/comma separators.
    Invalid pairs are silently skipped.
    """
    result: List[Point] = []
    for token in s.strip().split():
        parts = token.split(",")
        if len(parts) == 2:
            try:
                result.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return result


# ---------------------------------------------------------------------------
# Area
# ---------------------------------------------------------------------------

def polygon_area(pts: List[Point]) -> float:
    """
    Compute unsigned polygon area using the Shoelace (Gauss) formula.
    Works for any simple (non-self-intersecting) polygon, convex or concave.
    Returns 0.0 for degenerate inputs (< 3 points).
    """
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return abs(acc) * 0.5


# ---------------------------------------------------------------------------
# Centroid — area-weighted (correct for any simple polygon)
# ---------------------------------------------------------------------------

def polygon_centroid(pts: List[Point]) -> Optional[Dict[str, float]]:
    """
    Compute the true area-weighted centroid of a simple polygon.

    Uses the standard formula derived from Green's theorem:
        C_x = (1 / 6A) * sum((x_i + x_{i+1}) * (x_i*y_{i+1} - x_{i+1}*y_i))
        C_y = (1 / 6A) * sum((y_i + y_{i+1}) * (x_i*y_{i+1} - x_{i+1}*y_i))

    Falls back to vertex mean for degenerate polygons.
    Returns None for empty input.

    NOTE: This is NOT the same as the average of vertex coordinates.
    The vertex average is wrong for non-uniform polygon shapes (e.g.
    L-shaped rooms or any room with asymmetric vertex distribution).
    """
    if not pts:
        return None
    n = len(pts)
    if n < 3:
        return {
            "x": sum(p[0] for p in pts) / n,
            "y": sum(p[1] for p in pts) / n,
        }

    # Signed area (preserves sign for direction-aware formula)
    signed_area = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        signed_area += x0 * y1 - x1 * y0
    signed_area *= 0.5

    if abs(signed_area) < 1e-10:
        # Degenerate: collinear or zero-area polygon
        return {
            "x": sum(p[0] for p in pts) / n,
            "y": sum(p[1] for p in pts) / n,
        }

    cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross

    factor = 1.0 / (6.0 * signed_area)
    return {"x": float(cx * factor), "y": float(cy * factor)}


# ---------------------------------------------------------------------------
# Bounding box
# ---------------------------------------------------------------------------

def polygon_to_bbox(pts: List[Point]) -> Optional[Dict[str, float]]:
    """Axis-aligned bounding box of a polygon."""
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return {
        "x_min": float(x_min),
        "y_min": float(y_min),
        "x_max": float(x_max),
        "y_max": float(y_max),
        "width": float(x_max - x_min),
        "height": float(y_max - y_min),
    }


# ---------------------------------------------------------------------------
# Point-in-polygon (ray casting)
# ---------------------------------------------------------------------------

def point_in_polygon(x: float, y: float, pts: List[Point]) -> bool:
    """
    Ray-casting algorithm for point-in-polygon test.
    Returns True if (x, y) is strictly inside the polygon.
    Handles edge cases (horizontal edges) via a small epsilon in denominator.
    """
    n = len(pts)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y):
            denom = yj - yi
            if abs(denom) > 1e-12:
                intersect_x = (xj - xi) * (y - yi) / denom + xi
                if x < intersect_x:
                    inside = not inside
        j = i
    return inside


# ---------------------------------------------------------------------------
# Coordinate scaling (for mapping SVG coords → normalised image space)
# ---------------------------------------------------------------------------

def scale_points(
    pts: List[Point],
    scale: float,
    x_offset: float,
    y_offset: float,
) -> List[Point]:
    """
    Apply the affine transform produced by resize_with_padding to a polygon.

    The transform is:  x_new = x_orig * scale + x_offset
                       y_new = y_orig * scale + y_offset

    scale and offsets come directly from resize_with_padding().
    """
    return [(x * scale + x_offset, y * scale + y_offset) for x, y in pts]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def centroid_of_points(pts: List[Point]) -> Optional[Point]:
    """Simple vertex mean (fast; use polygon_centroid for accuracy)."""
    if not pts:
        return None
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def euclidean(a: Point, b: Point) -> float:
    """Euclidean distance between two points."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)
