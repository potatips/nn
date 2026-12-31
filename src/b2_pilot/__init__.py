"""B2 Pilot implementation package (Hoàng Khang · Tasks 10, 18, 19, 20).

Modules in this branch are intentionally named to avoid colliding with Minh Tuấn's
`src/b2_pilot/` files (`fake_slots.py`, `probes.py`, `swap_delta.py`) so both
branches can merge cleanly into the shared Pilot pipeline:
  - `gpu_budget.py`       — Task 10: Measured GPU wall-time & VRAM budget vs 100 GPU-h cap
  - `io_contracts.py`     — Shared loaders compatible with `MinhTuan` `.pt`/`.npz`/CSV & manifests
  - `learned_controls.py` — Task 18: All 9 methods incl. 3 matched controls @ 8,196 B/clip
  - `protocol_lock.py`    — Task 19: Dev-only strongest control selector & SHA-256 lock
  - `heldout_eval.py`     — Task 20: Seeds (17, 43) held-out eval, payload audit & GO/NO-GO
"""
