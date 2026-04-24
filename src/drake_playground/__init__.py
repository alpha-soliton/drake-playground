"""drake-playground

Experiments with Drake. The first one implements the Singularity-Robust (SR)
inverse of the Jacobian introduced by Nakamura & Hanafusa (ASME JDSMC, 1986)
and applies it to the 7-DOF KUKA LBR iiwa.
"""

from drake_playground.sr_inverse import (
    manipulability,
    pseudoinverse,
    sr_inverse,
    auto_scale_factor,
    sr_inverse_auto,
)

__all__ = [
    "manipulability",
    "pseudoinverse",
    "sr_inverse",
    "auto_scale_factor",
    "sr_inverse_auto",
]
