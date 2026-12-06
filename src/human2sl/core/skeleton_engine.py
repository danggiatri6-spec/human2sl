"""Skeleton Engine: skeleton hierarchy and SL Bento compatibility interfaces."""

from __future__ import annotations

from typing import List

from human2sl.core.models import SkeletonData
from human2sl.specs.sl_spec import SL_BASE_BONES


def validate_skeleton_for_sl(skeleton: SkeletonData) -> List[str]:
    """Check skeleton compatibility against Second Life base bone names.

    Returns a list of human-readable warning/error messages (empty if valid).
    """
    issues: List[str] = []
    if not skeleton.bones:
        issues.append("Skeleton contains no bones.")
        return issues

    missing_base = [b for b in SL_BASE_BONES if b not in skeleton.bones]
    if missing_base:
        issues.append(f"Missing SL base bones: {', '.join(missing_base)}")

    return issues
