"""Second Life native specification constants & interface reserved for future shared SDK."""

from __future__ import annotations

from typing import Protocol, Tuple

SL_MAX_BONE_INFLUENCES: int = 4
SL_MAX_JOINTS_PER_MESH_OBJECT: int = 110
# Required by LLModelPreview::isRigLegacy() in the Second Life Viewer 26.5
# model uploader when uploading standard skin weights without custom joint offsets.
SL_VIEWER_LEGACY_REQUIRED_JOINTS: Tuple[str, ...] = (
    "mPelvis", "mTorso", "mChest", "mNeck", "mHead",
    "mHipRight", "mKneeRight", "mFootRight",
    "mHipLeft", "mKneeLeft", "mFootLeft",
)
# Separate 19-joint gate used by Viewer when uploading custom joint positions.
SL_VIEWER_JOINT_POSITION_REQUIRED_JOINTS: Tuple[str, ...] = (
    "mPelvis", "mTorso", "mChest", "mNeck", "mHead",
    "mCollarLeft", "mShoulderLeft", "mElbowLeft", "mWristLeft",
    "mCollarRight", "mShoulderRight", "mElbowRight", "mWristRight",
    "mHipRight", "mKneeRight", "mFootRight",
    "mHipLeft", "mKneeLeft", "mFootLeft",
)
SL_SUPPORTED_TEXTURE_SIZES: Tuple[int, ...] = (1024, 2048)
SL_BENTO_TOTAL_BONES: int = 133
SL_COLLISION_VOLUME_COUNT: int = 26

# Core Second Life avatar base bones (expanded with full Bento set in Phase 4)
SL_BASE_BONES: Tuple[str, ...] = (
    "mPelvis",
    "mTorso",
    "mChest",
    "mNeck",
    "mHead",
)


class SLSpecProvider(Protocol):
    """Protocol reserved for future shared SL specification library."""

    @property
    def max_bone_influences(self) -> int: ...

    @property
    def supported_texture_sizes(self) -> Tuple[int, ...]: ...
