"""LGE-mask axes used for the initial cine-to-LGE transform."""

from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

try:
    from skimage.morphology import skeletonize
except Exception:  # optional; farthest contact points are the fallback
    skeletonize = None


def normalize(vector, eps=1e-12):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return vector * 0.0 if norm < eps else vector / norm


def project_to_plane(vector, normal):
    normal = normalize(normal)
    return vector - np.dot(vector, normal) * normal


def _index_to_world_affine(image):
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = direction @ np.diag(spacing)
    transform[:3, 3] = origin
    return transform


def _index_to_world(transform, points_xyz):
    points = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    return (transform @ homogeneous.T).T[:, :3]


def _largest_component(binary):
    labels, count = ndi.label(binary.astype(np.uint8), structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return binary.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _boundary(binary):
    eroded = ndi.binary_erosion(binary, structure=np.ones((3, 3), dtype=bool))
    return binary & ~eroded


def _farthest_pair(points_yx):
    if len(points_yx) < 2:
        return np.zeros((0, 2), dtype=np.int32)
    points = points_yx.astype(np.float64)
    distance2 = np.sum((points[:, None] - points[None, :]) ** 2, axis=-1)
    first, second = np.unravel_index(int(np.argmax(distance2)), distance2.shape)
    return np.asarray([points_yx[first], points_yx[second]], dtype=np.int32)


def _insertion_points(mask, contact_dilate=1, min_pixels=10):
    per_slice = {}
    structure = np.ones((3, 3), dtype=bool)
    for z, plane in enumerate(mask):
        rv, myocardium = plane == 1, plane == 2
        if int(rv.sum()) < min_pixels or int(myocardium.sum()) < min_pixels:
            continue
        rv_dilated = rv.copy()
        for _ in range(contact_dilate):
            rv_dilated = ndi.binary_dilation(rv_dilated, structure=structure)
        contact = _largest_component(_boundary(myocardium) & rv_dilated)
        if int(contact.sum()) < 5:
            continue
        candidates = np.argwhere(contact)
        if skeletonize is not None:
            skeleton = skeletonize(contact)
            neighbours = ndi.convolve(
                skeleton.astype(np.int32), np.ones((3, 3), dtype=np.int32),
                mode="constant", cval=0,
            )
            endpoints = np.argwhere(skeleton & (neighbours == 2))
            if len(endpoints) >= 2:
                candidates = endpoints
        pair = _farthest_pair(candidates)
        if pair.shape == (2, 2):
            per_slice[z] = np.asarray(
                [[z, pair[0, 0], pair[0, 1]], [z, pair[1, 0], pair[1, 1]]],
                dtype=np.float64,
            )
    return per_slice


def get_mask_vector(mask_path: str | Path, contact_dilate=1, use_mid_slices=5):
    """Return LGE base-to-apex axis, septal axis, and LV slice centroids."""
    image = sitk.ReadImage(str(mask_path))
    mask = sitk.GetArrayFromImage(image).astype(np.int16)
    mask[mask == 4] = 2
    index_to_world = _index_to_world_affine(image)

    centroids, areas = [], []
    for z, plane in enumerate(mask):
        lv = plane == 3
        area = int(lv.sum())
        if area < 30:
            continue
        y, x = np.where(lv)
        centroids.append(_index_to_world(index_to_world, [x.mean(), y.mean(), z])[0])
        areas.append(area)
    if len(centroids) < 3:
        raise RuntimeError("not enough LV slices to estimate the long axis")
    centroids = np.asarray(centroids)
    center = centroids.mean(axis=0)
    covariance = (centroids - center).T @ (centroids - center)
    _, vectors = np.linalg.eigh(covariance)
    long_axis = normalize(vectors[:, -1])
    correlation = np.corrcoef(np.asarray(areas), (centroids - center) @ long_axis)[0, 1]
    if not np.isfinite(correlation):
        correlation = 0.0
    if correlation > 0:
        long_axis = -long_axis

    insertions = _insertion_points(mask, contact_dilate=contact_dilate)
    slices = sorted(insertions)
    if len(slices) < use_mid_slices:
        raise RuntimeError("not enough RV-LVM contact slices to estimate the septal axis")
    middle = slices[len(slices) // 2]
    half = use_mid_slices // 2
    selected = [z for z in range(middle - half, middle + half + 1) if z in insertions]
    insertion_centers, lv_centers = [], []
    for z in selected:
        midpoint_yx = insertions[z][:, 1:3].mean(axis=0)
        insertion_centers.append(
            _index_to_world(index_to_world, [midpoint_yx[1], midpoint_yx[0], z])[0]
        )
        y, x = np.where(mask[z] == 3)
        lv_centers.append(_index_to_world(index_to_world, [x.mean(), y.mean(), z])[0])
    septal_axis = normalize(
        project_to_plane(
            np.mean(insertion_centers, axis=0) - np.mean(lv_centers, axis=0),
            long_axis,
        )
    )
    if np.linalg.norm(septal_axis) < 1e-6:
        raise RuntimeError("septal axis is degenerate")
    return long_axis, septal_axis, centroids
