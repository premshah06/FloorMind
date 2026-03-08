"""
FloorMind Data Pipeline — shared utilities package.

Import order for downstream notebooks:
    from floormind_pipeline.config      import PipelineConfig, setup_logging
    from floormind_pipeline.geometry    import (polygon_area, polygon_centroid,
                                                polygon_to_bbox, scale_points)
    from floormind_pipeline.svg_parser  import parse_svg_annotation, is_plan_usable
    from floormind_pipeline.image_utils import resize_with_padding
    from floormind_pipeline.io_utils    import (discover_plan_dirs, choose_image_file,
                                                write_jsonl, load_jsonl)
"""

from .config import PipelineConfig, setup_logging
from .geometry import (
    parse_svg_points_string,
    polygon_area,
    polygon_centroid,
    polygon_to_bbox,
    scale_points,
    point_in_polygon,
    centroid_of_points,
    euclidean,
)
from .svg_parser import parse_svg_annotation, is_plan_usable, ROOM_TYPE_MAP
from .image_utils import resize_with_padding, compute_svg_polygon_transform
from .io_utils import (
    find_project_root,
    discover_plan_dirs,
    choose_image_file,
    write_jsonl,
    load_jsonl,
    load_jsonl_iter,
)

__all__ = [
    "PipelineConfig",
    "setup_logging",
    "parse_svg_points_string",
    "polygon_area",
    "polygon_centroid",
    "polygon_to_bbox",
    "scale_points",
    "point_in_polygon",
    "centroid_of_points",
    "euclidean",
    "parse_svg_annotation",
    "is_plan_usable",
    "ROOM_TYPE_MAP",
    "resize_with_padding",
    "find_project_root",
    "discover_plan_dirs",
    "choose_image_file",
    "write_jsonl",
    "load_jsonl",
    "load_jsonl_iter",
]
