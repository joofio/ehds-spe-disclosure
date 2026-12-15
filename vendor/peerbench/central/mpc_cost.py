"""Formula-based MPC cost estimates (15.4). No protocol is executed; these are estimates, not measurements."""
from __future__ import annotations

import math


def cost_rss3(A: int, H: int = 9) -> dict:
    """3-party replicated secret sharing, honest majority: each hospital shares c_h and v_h (2 A ring elements of 8 B) to 3 parties."""
    inputs = H * 2 * A * 8 * 2
    n_dot = H * (H - 1) // 2
    return dict(family="3PC replicated (honest majority)", A=A, inputs_bytes=inputs, rounds_low=8, rounds_high=12,
                online_note="inner product = 1 reshare of 1 element regardless of length", n_dot_products=n_dot,
                n_comparisons=n_dot, comparison_rounds=int(math.log2(64)) + 2)


def cost_beaver2(A: int, H: int = 9) -> dict:
    n_dot = H * (H - 1) // 2
    return dict(family="2PC Beaver dot-product triples", A=A, online_bytes=n_dot * 2 * A * 8, rounds=10,
                note="offline triple generation (OT/HE) dominates; order of magnitude unverified")


def cost_he(A: int, H: int = 9, slots: int = 4096) -> dict:
    ct = math.ceil(A / slots)
    return dict(family="threshold HE with packing", A=A, ciphertexts_per_hospital=ct, rounds_low=2, rounds_high=3,
                note="size depends on parameters (ciphertext bytes not claimed)")


def cost_tee(A: int, H: int = 9) -> dict:
    return dict(family="TEE", A=A, bytes_per_hospital=A * 8, rounds=1, note="hardware trust; side channels")
