"""Text normalization and lightweight radiology feature helpers."""

from __future__ import annotations

import math
import re
from datetime import date, datetime

NORMALIZER_VERSION = "2026-04-24-v1"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SPACE_RE = re.compile(r"\s+")

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "ap",
    "bi",
    "bilat",
    "bilateral",
    "cntrs",
    "cntrst",
    "complete",
    "con",
    "contrast",
    "for",
    "frontal",
    "lat",
    "left",
    "limited",
    "min",
    "of",
    "only",
    "pa",
    "right",
    "rt",
    "lt",
    "the",
    "to",
    "view",
    "views",
    "w",
    "with",
    "wo",
    "without",
}

BODY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("breast", re.compile(r"\b(mam|mamm|breast)\b")),
    ("chest", re.compile(r"\b(chest|lung|thorax|pulmonary|rib|mediastinum)\b")),
    (
        "abdomen_pelvis",
        re.compile(
            r"\b(abd|abdomen|pelv|pelvis|kidney|renal|urogram|bladder|liver|"
            r"gallbladder|pancreas|spleen|adrenal)\b"
        ),
    ),
    (
        "head_neck",
        re.compile(
            r"\b(head|brain|neck|carotid|sinus|maxfacial|facial|mandible|"
            r"thyroid|soft tissue neck)\b"
        ),
    ),
    ("spine", re.compile(r"\b(spine|cervical|thoracic|lumbar|sacrum|cerv|lumb)\b")),
    (
        "lower_extremity",
        re.compile(
            r"\b(knee|hip|femur|tibia|fibula|ankle|foot|feet|leg|lower extrem|"
            r"le|calf|toe)\b"
        ),
    ),
    (
        "upper_extremity",
        re.compile(
            r"\b(shoulder|humerus|elbow|forearm|wrist|hand|finger|upper extrem|ue)\b"
        ),
    ),
    ("cardiac", re.compile(r"\b(heart|cardiac|coronary|echo|tte|myo|stress|spect)\b")),
    ("bone_density", re.compile(r"\b(dxa|bone density|hip spine)\b")),
    ("pelvis_gyn", re.compile(r"\b(pelvic|transvag|uterus|hystero|ovary|ovarian)\b")),
    ("vascular", re.compile(r"\b(vascular|vas|venous|doppler|carotid|aaa|aorta)\b")),
    ("gi_fluoro", re.compile(r"\b(barium|swallow|cookie|esophagram|fluoro)\b")),
)


def normalize_description(value: object) -> str:
    """Normalize study descriptions while preserving clinically useful tokens."""

    text = str(value or "").lower()
    replacements = {
        "w/o": " without ",
        "wo/": " without ",
        "w/": " with ",
        "non-con": " without contrast ",
        "non con": " without contrast ",
        "cntrst": " contrast ",
        "cntrs": " contrast ",
        "contrst": " contrast ",
        "abd/pel": " abdomen pelvis ",
        "abd_pel": " abdomen pelvis ",
        "head/brain": " head brain ",
        "rt": " right ",
        "lt": " left ",
        "bilat": " bilateral ",
        "bi ": " bilateral ",
    }
    for needle, replacement in replacements.items():
        text = text.replace(needle, replacement)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def modality(normalized_description: str) -> str:
    text = normalized_description
    if re.search(r"\b(mam|mammography|mammo|tomo)\b", text):
        return "mam"
    if re.search(r"\b(dxa|bone density)\b", text):
        return "dxa"
    if re.search(r"\b(echo|tte|transthoracic)\b", text):
        return "echo"
    if re.search(r"\b(pet|spect|myo perf|nuclear|nm|vq|perfusion)\b", text):
        return "nm"
    if re.search(r"\b(ct|cta|computed tomography|angiogram)\b", text):
        return "ct"
    if re.search(r"\b(mri|mr)\b", text):
        return "mri"
    if re.search(r"\b(ultrasound|sonogram|us)\b", text):
        return "us"
    if re.search(r"\b(vas|venous|doppler|carotid)\b", text):
        return "vas"
    if re.search(r"\b(barium|swallow|cookie|esophagram|fluoro)\b", text):
        return "fl"
    if re.search(r"\b(xr|xray|x ray|radiograph|view|views|chest 1|chest 2)\b", text):
        return "xr"
    return "other"


def body_regions(normalized_description: str) -> tuple[str, ...]:
    regions = tuple(name for name, pattern in BODY_PATTERNS if pattern.search(normalized_description))
    return regions or ("other",)


def laterality(normalized_description: str) -> str:
    has_left = bool(re.search(r"\b(left|lt)\b", normalized_description))
    has_right = bool(re.search(r"\b(right|rt)\b", normalized_description))
    has_bilateral = bool(re.search(r"\b(bilateral|bilat|bi)\b", normalized_description))
    if has_bilateral or (has_left and has_right):
        return "bilateral"
    if has_left:
        return "left"
    if has_right:
        return "right"
    return "none"


def laterality_compatible(current_laterality: str, prior_laterality: str) -> bool:
    return (
        "none" in {current_laterality, prior_laterality}
        or "bilateral" in {current_laterality, prior_laterality}
        or current_laterality == prior_laterality
    )


def contrast_status(normalized_description: str) -> str:
    has_with = bool(re.search(r"\b(with|w)\b", normalized_description))
    has_without = bool(re.search(r"\b(without|wo)\b", normalized_description))
    if has_with and has_without:
        return "with_without"
    if has_with:
        return "with"
    if has_without:
        return "without"
    return "unspecified"


def token_set(normalized_description: str) -> set[str]:
    return {
        token
        for token in normalized_description.split()
        if len(token) >= 3 and token not in _STOP_WORDS
    }


def token_jaccard(current_tokens: set[str], prior_tokens: set[str]) -> float:
    if not current_tokens and not prior_tokens:
        return 0.0
    union = current_tokens | prior_tokens
    if not union:
        return 0.0
    return len(current_tokens & prior_tokens) / len(union)


def parse_date(value: object) -> date | None:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if not value:
        return None
    text = str(value)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return datetime.strptime(text[:10], "%Y-%m-%d").date()
        except ValueError:
            return None


def days_between(current_date: object, prior_date: object) -> float:
    current = parse_date(current_date)
    prior = parse_date(prior_date)
    if current is None or prior is None:
        return math.nan
    return float((current - prior).days)


def date_gap_bin(days_delta: float) -> str:
    if math.isnan(days_delta):
        return "missing"
    if days_delta < 0:
        return "future_prior"
    if days_delta <= 7:
        return "0_7d"
    if days_delta <= 30:
        return "8_30d"
    if days_delta <= 180:
        return "31_180d"
    if days_delta <= 365:
        return "181_365d"
    if days_delta <= 365 * 2:
        return "1_2y"
    if days_delta <= 365 * 5:
        return "2_5y"
    return "5y_plus"

