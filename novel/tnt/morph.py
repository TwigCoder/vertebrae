import torch
import numpy as np
from typing import List, Tuple
from scipy.spatial import ConvexHull


def procrustes_align(landmarks_list: List[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Align landmarks using generalized Procrustes analysis."""
    device = landmarks_list[0].device

    aligned = []
    for lm in landmarks_list:
        centroid = lm.mean(dim=0)
        centered = lm - centroid
        scale = torch.sqrt((centered ** 2).sum())
        aligned.append(centered / scale)

    mean_shape = torch.stack(aligned).mean(dim=0)

    for _ in range(50):
        old_mean = mean_shape.clone()

        new_aligned = []
        for lm in aligned:
            H = lm.T @ mean_shape
            U, S, Vt = torch.linalg.svd(H)
            R = Vt.T @ U.T
            if torch.det(R) < 0:
                Vt[-1, :] *= -1
                R = Vt.T @ U.T
            new_aligned.append(lm @ R)

        aligned = new_aligned
        mean_shape = torch.stack(aligned).mean(dim=0)
        mean_shape = mean_shape / torch.sqrt((mean_shape ** 2).sum())

        if torch.sqrt(((mean_shape - old_mean) ** 2).sum()) < 1e-6:
            break

    return aligned, mean_shape


def extract_shape_invariants(lm: np.ndarray) -> np.ndarray:
    """Extract position-invariant shape features from landmarks."""
    n = len(lm)
    centroid = lm.mean(axis=0)
    centered = lm - centroid

    cov = centered.T @ centered / n
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    eigenvalues = np.sort(eigenvalues)[::-1]

    shape_compactness = eigenvalues[2] / eigenvalues[0] if eigenvalues[0] > 1e-8 else 0
    shape_elongation = eigenvalues[1] / eigenvalues[0] if eigenvalues[0] > 1e-8 else 0
    shape_flatness = eigenvalues[2] / eigenvalues[1] if eigenvalues[1] > 1e-8 else 0

    distances = []
    for i in range(n):
        for j in range(i+1, n):
            distances.append(np.linalg.norm(lm[i] - lm[j]))
    distances = np.array(distances)

    dist_mean = np.mean(distances)
    dist_std = np.std(distances)
    dist_cv = dist_std / dist_mean if dist_mean > 1e-8 else 0
    dist_range = np.max(distances) - np.min(distances)

    radii = np.linalg.norm(centered, axis=1)
    radial_symmetry = np.std(radii) / np.mean(radii) if np.mean(radii) > 1e-8 else 0

    angles = []
    for i in range(min(n, 15)):
        for j in range(min(n, 15)):
            for k in range(min(n, 15)):
                if i < j < k:
                    v1 = lm[j] - lm[i]
                    v2 = lm[k] - lm[j]
                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)
                    if norm1 > 1e-8 and norm2 > 1e-8:
                        cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1, 1)
                        angles.append(np.arccos(cos_angle))

    if len(angles) > 0:
        angles = np.array(angles)
        angle_mean = np.mean(angles)
        angle_std = np.std(angles)
        angle_skew = np.mean((angles - angle_mean) ** 3) / (angle_std ** 3 + 1e-8)
    else:
        angle_mean = angle_std = angle_skew = 0

    hull_volume = 0
    if n >= 4:
        hull = ConvexHull(lm)
        hull_volume = hull.volume

    surface_complexity = len(distances) / (n + 1e-8)

    return np.array([
        shape_compactness,
        shape_elongation,
        shape_flatness,
        dist_mean,
        dist_std,
        dist_cv,
        dist_range,
        radial_symmetry,
        angle_mean,
        angle_std,
        angle_skew,
        hull_volume,
        surface_complexity
    ])


def extract_features(landmarks: torch.Tensor, group: str = None) -> np.ndarray:
    """Extract morphological features from landmarks."""
    lm = landmarks.cpu().numpy() if torch.is_tensor(landmarks) else landmarks
    return extract_shape_invariants(lm)


def compute_distance_matrix(features: np.ndarray, method: str = 'euclidean') -> np.ndarray:
    """Compute pairwise distance matrix from feature vectors."""
    n = len(features)

    if method == 'mahalanobis' and n > features.shape[1]:
        mean = features.mean(axis=0)
        centered = features - mean
        cov = np.cov(centered, rowvar=False)
        cov_inv = np.linalg.pinv(cov)
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                diff = features[i] - features[j]
                dist = np.sqrt(diff @ cov_inv @ diff.T)
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
        return dist_matrix

    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            dist = np.linalg.norm(features[i] - features[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
    return dist_matrix
