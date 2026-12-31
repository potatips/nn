"""Foundational CPU modules for ICCV 2027 B2 (Budgeted Predictive-Complement Representation).

Covers P1 Tasks 1-7:
- Task 1: Toy pipeline tensor shapes, forward pass, training loop, and gradient check.
- Task 2: Controlled 2x2 factorial simulator, failure mode, strongest controls, grouped split manifest, and stopping criteria.
- Task 3: Hand-worked metrics, paired scene-level bootstrap, and GO/PIVOT/INCONCLUSIVE/NO-GO evaluation.
- Task 4: Exact CPU-verified V-JEPA 2.1 ViT-B/16 (384x384) encoder & predictor spec and 8f/16f trace.
- Task 6: DraftB2ClipRenderer, exact cue-flip verification, and unified B2 CPU readiness helpers.
- Task 7: Ready-to-run pre-GPU gate spec, zero-leakage boundary check, CPU worked example, and readiness charts.
"""

from b2_foundations.locality_renderer import (
    LocalityB2ClipRenderer,
    LowFreqPredictableBgB2Renderer,
    MinorityDistractorB2Renderer,
    PredictableClutterB2Renderer,
)

__all__ = [
    "LocalityB2ClipRenderer",
    "LowFreqPredictableBgB2Renderer",
    "MinorityDistractorB2Renderer",
    "PredictableClutterB2Renderer",
    "locality_renderer",
    "task1_toy_pipeline",
    "task2_controlled_experiments",
    "task3_metrics_and_bootstrap",
    "task4_vjepa21_arch",
    "task6_cpu_readiness",
    "task7_ready_to_run",
]
