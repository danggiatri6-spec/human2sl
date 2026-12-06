"""Second Life native specification constants & interface reserved for future shared SDK."""

from __future__ import annotations

from typing import Protocol, Tuple

SL_MAX_BONE_INFLUENCES: int = 4
SL_SUPPORTED_TEXTURE_SIZES: Tuple[int, ...] = (1024, 2048)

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
