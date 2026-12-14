"""Folketellinga 1920: taksonomi, skjemamalar, sideklassifisering og transkribering."""

from py_scripts.census1920.classify import (
    ClassificationResult,
    ImageGeometry,
    classify_image,
    inspect_image_geometry,
    read_jpeg_size,
)
from py_scripts.census1920.taxonomy import (
    area_type,
    is_by,
    normalize_knr,
    normalize_level,
    resolve_template_id,
    resolve_template_path,
    resolve_template_path_by_id,
    uses_nord_17ab,
)
from py_scripts.census1920.templates import (
    build_transcription_prompts,
    extract_json_object,
    load_template,
    validate_template_dict,
    validate_transcription_output,
)
from py_scripts.census1920.visual_classifier import (
    FastVisualClassifier,
    VisualClassification,
    get_default_classifier,
)

__all__ = [
    "ClassificationResult",
    "FastVisualClassifier",
    "ImageGeometry",
    "VisualClassification",
    "area_type",
    "build_transcription_prompts",
    "classify_image",
    "extract_json_object",
    "get_default_classifier",
    "inspect_image_geometry",
    "is_by",
    "load_template",
    "normalize_knr",
    "normalize_level",
    "read_jpeg_size",
    "resolve_template_id",
    "resolve_template_path",
    "resolve_template_path_by_id",
    "uses_nord_17ab",
    "validate_template_dict",
    "validate_transcription_output",
]
