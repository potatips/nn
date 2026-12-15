"""Pilot code for ICCV 2027 B2 (runs on CPU or GPU).

- fake_slots: random p, r slots with answers hidden in known places, for testing before real z/p exist.
- swap_delta: reference decoders and paired swap gain Delta (proposal p.5, section 2, steps 1-2).
"""

__all__ = ["fake_slots", "swap_delta"]
