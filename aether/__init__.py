"""AETHER: Adaptive Evidence-driven Topological Hypothesis and Entity Recognition."""

from aether.config import AetherConfig
from aether.pipeline import AetherPipeline
from aether.types import (
    CandidateRegion,
    Detection,
    EvidenceBreakdown,
    ExemplarPrototype,
    FeatureVector,
    PipelineResult,
)

__all__ = [
    "AetherConfig",
    "AetherPipeline",
    "CandidateRegion",
    "Detection",
    "EvidenceBreakdown",
    "ExemplarPrototype",
    "FeatureVector",
    "PipelineResult",
]
