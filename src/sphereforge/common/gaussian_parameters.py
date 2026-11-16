"""Helpers for Gaussian parameter encodings used across stages.

SphereForge stores Gaussian opacities and scales in two slightly different
representations depending on the stage:

- Stage 5 commonly writes activated values directly to PLY.
- Stage 6 optimization works in raw parameter space and writes logit opacities
  and log-scales to PLY checkpoints / outputs.

These helpers make later stages robust to either representation.
"""

from __future__ import annotations

import numpy as np


def opacities_to_activated(opacities: np.ndarray) -> np.ndarray:
    """Convert Gaussian opacities to the activated [0, 1] domain.

    Args:
        opacities: Opacity array in either activated form or raw logit form.

    Returns:
        Array with the same shape containing activated opacities.
    """
    opacities = np.asarray(opacities, dtype=np.float32)
    if opacities.size == 0:
        return opacities.copy()
    if np.all((opacities >= 0.0) & (opacities <= 1.0)):
        return np.clip(opacities, 0.0, 1.0)
    clipped = np.clip(opacities, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def scales_to_activated(scales: np.ndarray) -> np.ndarray:
    """Convert Gaussian scales to positive activated values.

    Args:
        scales: Scale array in either activated form or raw log-scale form.

    Returns:
        Array with the same shape containing positive scales.
    """
    scales = np.asarray(scales, dtype=np.float32)
    if scales.size == 0:
        return scales.copy()
    if np.any(scales <= 0.0):
        return np.exp(np.clip(scales, -20.0, 20.0))
    return np.maximum(scales, 1e-12)


def attenuate_opacities(opacities: np.ndarray, factor: float) -> np.ndarray:
    """Reduce opacities while preserving the input encoding.

    Args:
        opacities: Opacity array in activated or raw-logit form.
        factor: Multiplicative attenuation factor in activated space.

    Returns:
        Array with the same shape and encoding as the input.
    """
    if factor <= 0.0:
        raise ValueError(f"factor must be positive, got {factor}")

    opacities = np.asarray(opacities, dtype=np.float32)
    if opacities.size == 0:
        return opacities.copy()
    if np.all((opacities >= 0.0) & (opacities <= 1.0)):
        return np.clip(opacities * factor, 0.0, 1.0)

    activated = np.clip(opacities_to_activated(opacities) * factor, 1e-6, 1.0 - 1e-6)
    return np.log(activated / (1.0 - activated))


def inflate_scales(scales: np.ndarray, factor: float) -> np.ndarray:
    """Increase Gaussian scales while preserving the input encoding.

    Args:
        scales: Scale array in activated or raw-log-scale form.
        factor: Multiplicative inflation factor in activated space.

    Returns:
        Array with the same shape and encoding as the input.
    """
    if factor <= 0.0:
        raise ValueError(f"factor must be positive, got {factor}")

    scales = np.asarray(scales, dtype=np.float32)
    if scales.size == 0:
        return scales.copy()
    if np.any(scales <= 0.0):
        return scales + np.log(factor)
    return scales * factor


def to_standard_3dgs_encoding(
    opacities: np.ndarray, scales: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Encode opacities and scales the way standard 3DGS PLY files store them.

    The reference 3DGS format (read by SuperSplat, gaussian-splats-3d, Spark,
    nerfstudio, ...) stores ``opacity`` as a logit and ``scale_*`` as natural
    logs; viewers apply ``sigmoid`` and ``exp`` on load. SphereForge stages
    pass activated values between themselves, so a file written that way is
    misread by every viewer: an activated scale of 0.01 is shown as
    ``exp(0.01) = 1.01`` scene units.

    Args:
        opacities: (N,) opacities in activated or logit form.
        scales: (N, 3) scales in activated or log form.

    Returns:
        Tuple ``(opacity_logits, log_scales)`` as float32 arrays.
    """
    activated_opacity = np.clip(opacities_to_activated(opacities), 1e-6, 1.0 - 1e-6)
    logits = np.log(activated_opacity / (1.0 - activated_opacity)).astype(np.float32)
    log_scales = np.log(np.maximum(scales_to_activated(scales), 1e-12)).astype(np.float32)
    return logits, log_scales


def cap_scales(
    scales: np.ndarray, max_activated: np.ndarray | float, log_encoded: bool | None = None
) -> np.ndarray:
    """Clamp Gaussian scales to a maximum while preserving the input encoding.

    Args:
        scales: Scale array ``(N, 3)`` in activated or raw-log-scale form.
        max_activated: Largest allowed activated scale, a scalar or ``(N,)``.
        log_encoded: Whether ``scales`` holds log scales. ``None`` infers it
            from the values; pass it when ``scales`` is a subset of a larger
            array, since a few rows can be ambiguous on their own.

    Returns:
        Array with the same shape and encoding as the input.
    """
    scales = np.asarray(scales, dtype=np.float32)
    if scales.size == 0:
        return scales.copy()
    if log_encoded is None:
        log_encoded = bool(np.any(scales <= 0.0))
    cap = np.asarray(max_activated, dtype=np.float32)
    if cap.ndim == 1:
        cap = cap[:, None]
    cap = np.maximum(cap, 1e-12)
    if log_encoded:
        return np.minimum(scales, np.log(cap)).astype(np.float32)
    return np.minimum(scales, cap).astype(np.float32)
