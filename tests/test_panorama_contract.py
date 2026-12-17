"""Check the 360 camera convention across projection, seeding and back-projection."""

from pathlib import Path

import numpy as np

from sphereforge.stages.stage02_cubemap.cubemap import _direction_to_erp_uv
from sphereforge.stages.stage05_seeding.pipeline import _frame_pano_pose
from sphereforge.stages.stage05_seeding.projection import project_to_3d


def _check_pixels(xyz: np.ndarray, height: int, width: int) -> None:
    cols, rows = _direction_to_erp_uv(xyz, width, height)
    y, x = np.indices((height, width))
    error = (cols - x.ravel() + width / 2) % width - width / 2
    # Longitude at the pole is undefined.
    assert np.abs(error[width:]).max() < 1e-3
    assert np.abs(rows - y.ravel()).max() < 1e-3


def test_projected_erp_rays_return_to_original_pixels() -> None:
    """Stage 5 must invert the common Stage 2 and Stage 4 ERP mapping."""
    h, w = 128, 256
    xyz, _ = project_to_3d(np.zeros((h, w, 3), np.uint8), np.ones((h, w), np.float32), stride=1)
    _check_pixels(xyz, h, w)


def test_panorama_origin_lands_at_camera_center() -> None:
    """A zero-offset sensor at identity rotation has center minus its translation."""
    model = {
        "images": {
            1: {
                "name": "pano_camera00/frame_000001.png",
                "qw": 1.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "tx": 2.0,
                "ty": -3.0,
                "tz": 5.0,
            }
        }
    }
    manifest = {"cameras": [{"name": "pano_camera00", "yaw_deg": 0.0, "pitch_deg": 0.0}]}
    transform = _frame_pano_pose(model, Path("frame_000001.png"), manifest)
    assert transform is not None
    np.testing.assert_allclose(transform[:3, 3], [-2.0, 3.0, -5.0], atol=1e-7)


def test_spherical_inverse_matches_stage02() -> None:
    """Verify the inverse analytically against the Stage 2 convention."""
    h, w = 128, 256
    v, u = np.indices((h, w))
    phi = np.pi * v.ravel() / h
    theta = 2 * np.pi * u.ravel() / w
    xyz = np.column_stack([-np.sin(phi) * np.sin(theta), np.cos(phi), np.sin(phi) * np.cos(theta)])
    _check_pixels(xyz, h, w)
