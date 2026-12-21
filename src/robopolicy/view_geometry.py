"""Model-agnostic metric geometry from calibrated public camera observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """OpenCV camera axes with a pose in a shared reference frame."""

    pinhole: np.ndarray
    rotation: np.ndarray
    origin: np.ndarray

    def __post_init__(self):
        k = np.asarray(self.pinhole, dtype=np.float64).copy()
        r = np.asarray(self.rotation, dtype=np.float64).copy()
        t = np.asarray(self.origin, dtype=np.float64).copy()
        if k.shape != (3, 3) or r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("Expected two 3x3 matrices and one three-axis camera origin")
        if not all(np.isfinite(v).all() for v in (k, r, t)):
            raise ValueError("Camera calibration must be finite")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) < .99:
            raise ValueError("Camera rotation must be proper orthonormal")
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], (0, 0, 1)):
            raise ValueError("Invalid pinhole intrinsics")
        for name, arr in (("pinhole", k), ("rotation", r), ("origin", t)):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)

    def ray(self, pixel):
        p = np.asarray(pixel, dtype=np.float64)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError("A pixel requires two finite coordinates")
        direction = self.rotation @ np.linalg.solve(self.pinhole, [*p, 1])
        return direction / np.linalg.norm(direction)

    def project(self, point):
        camera = self.rotation.T @ (np.asarray(point) - self.origin)
        if camera[2] <= 0:
            return None
        point = self.pinhole @ camera
        return point[:2] / point[2]


@dataclass(frozen=True)
class Triangulation:
    point: np.ndarray
    reprojection_pixels: float
    ray_disagreement_metres: float
    condition: float


def triangulate(correspondences, *, max_pixel_error=12., max_ray_error=.025):
    """Intersect corresponding pixels, abstaining on ambiguous views or out-of-range rays.

    Each correspondence is (camera, pixel, weight). All inputs refer to the
    same image feature. Object box centers are only approximate correspondences.
    """
    observations = tuple(correspondences)
    if len(observations) < 2:
        return None
    constraints, targets, rays = [], [], []
    for camera, pixel, weight in observations:
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Triangulation weights must be finite and positive")
        ray = camera.ray(pixel)
        projection = np.eye(3) - np.outer(ray, ray)
        constraints.append(projection * np.sqrt(weight))
        targets.append((projection @ camera.origin) * np.sqrt(weight))
        rays.append(ray)
    if max(np.linalg.norm(np.cross(a, b)) for a in rays for b in rays) < .10:
        return None
    lhs = np.concatenate(constraints)
    rhs = np.concatenate(targets)
    point, _, rank, singular = np.linalg.lstsq(lhs, rhs, rcond=None)
    if rank < 3 or not np.isfinite(point).all():
        return None
    errors = []
    lateral = []
    for (camera, pixel, _), ray in zip(observations, rays, strict=True):
        predicted = camera.project(point)
        if predicted is None:
            return None
        errors.append(float(np.linalg.norm(predicted - pixel)))
        lateral.append(float(np.linalg.norm(np.cross(ray, point - camera.origin))))
    if max(errors) > max_pixel_error or max(lateral) > max_ray_error:
        return None
    point.setflags(write=False)
    return Triangulation(point, max(errors), max(lateral), float(singular[0]/singular[-1]))
