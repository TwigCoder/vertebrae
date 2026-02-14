import torch
import numpy as np
from typing import Tuple
from scipy.spatial.distance import pdist


def extract_landmark_features(landmarks: torch.Tensor) -> torch.Tensor:
    """
    Extract anatomical measurements from 28 landmarks.

    Args:
        landmarks: torch.Tensor
            Landmark positions of shape (28, 3).

    Returns:
        torch.Tensor
            Feature vector of shape (45,).
    """
    lm = landmarks.cpu().numpy()
    features = []

    centrum_length = np.linalg.norm(lm[0] - lm[1])
    centrum_width = np.linalg.norm(lm[2] - lm[3])
    centrum_height = np.linalg.norm(lm[4] - lm[5])

    centrum_aspect_AP = centrum_length / (centrum_width + 1e-8)
    centrum_aspect_DV = centrum_height / (centrum_width + 1e-8)

    centrum_points = lm[:6]
    centrum_centroid = centrum_points.mean(axis=0)
    centrum_cov = np.cov(centrum_points.T)
    centrum_eigvals = np.linalg.eigvalsh(centrum_cov)
    centrum_compactness = centrum_eigvals[0] / (centrum_eigvals[2] + 1e-8)

    centrum_volume_proxy = centrum_length * centrum_width * centrum_height
    centrum_surface_proxy = 2 * (centrum_length * centrum_width + centrum_length * centrum_height + centrum_width * centrum_height)

    features.extend([
        centrum_length,
        centrum_width,
        centrum_height,
        centrum_aspect_AP,
        centrum_aspect_DV,
        centrum_compactness,
        centrum_volume_proxy,
        centrum_surface_proxy
    ])

    canal_width = np.linalg.norm(lm[6] - lm[7])
    canal_height = np.linalg.norm(lm[8] - lm[9])

    arch_left = lm[7] - centrum_centroid
    arch_right = lm[6] - centrum_centroid
    arch_span_angle = np.arccos(np.clip(
        np.dot(arch_left, arch_right) / (np.linalg.norm(arch_left) * np.linalg.norm(arch_right) + 1e-8),
        -1.0, 1.0
    ))

    arch_expansion = canal_width / (centrum_width + 1e-8)
    arch_aspect = canal_height / (canal_width + 1e-8)

    pedicle_left_length = np.linalg.norm(lm[10] - lm[11])
    pedicle_right_length = np.linalg.norm(lm[12] - lm[13])
    pedicle_asymmetry = abs(pedicle_left_length - pedicle_right_length) / (0.5 * (pedicle_left_length + pedicle_right_length) + 1e-8)

    pedicle_robustness = (pedicle_left_length + pedicle_right_length) / (2 * centrum_height + 1e-8)

    zygapophysis_pre_width = np.linalg.norm(lm[14] - lm[15])
    zygapophysis_post_width = np.linalg.norm(lm[16] - lm[17])

    features.extend([
        canal_width,
        canal_height,
        arch_span_angle,
        arch_expansion,
        arch_aspect,
        pedicle_left_length,
        pedicle_right_length,
        pedicle_asymmetry,
        pedicle_robustness,
        zygapophysis_pre_width,
        zygapophysis_post_width
    ])

    spinous_apex = lm[18]
    spinous_base = centrum_centroid.copy()
    spinous_base[2] = centrum_centroid[2] + centrum_height / 2

    spinous_height = np.linalg.norm(spinous_apex - spinous_base)

    vertical = np.array([0, 0, 1])
    spinous_vector = spinous_apex - spinous_base
    spinous_angle = np.arccos(np.clip(
        np.dot(spinous_vector, vertical) / (np.linalg.norm(spinous_vector) + 1e-8),
        -1.0, 1.0
    ))

    transverse_left_tip = lm[19]
    transverse_right_tip = lm[20]
    transverse_span = np.linalg.norm(transverse_left_tip - transverse_right_tip)

    transverse_left_base = lm[21]
    transverse_right_base = lm[22]

    transverse_left_length = np.linalg.norm(transverse_left_tip - transverse_left_base)
    transverse_right_length = np.linalg.norm(transverse_right_tip - transverse_right_base)

    transverse_asymmetry = abs(transverse_left_length - transverse_right_length) / (0.5 * (transverse_left_length + transverse_right_length) + 1e-8)

    horizontal = np.array([1, 0, 0])
    transverse_left_vector = transverse_left_tip - transverse_left_base
    transverse_angle_left = np.arccos(np.clip(
        np.dot(transverse_left_vector, horizontal) / (np.linalg.norm(transverse_left_vector) + 1e-8),
        -1.0, 1.0
    ))

    transverse_right_vector = transverse_right_tip - transverse_right_base
    transverse_angle_right = np.arccos(np.clip(
        np.dot(transverse_right_vector, horizontal) / (np.linalg.norm(transverse_right_vector) + 1e-8),
        -1.0, 1.0
    ))

    features.extend([
        spinous_height,
        spinous_angle,
        transverse_span,
        transverse_left_length,
        transverse_right_length,
        transverse_asymmetry,
        transverse_angle_left,
        transverse_angle_right
    ])

    centrum_to_arch_ratio = centrum_volume_proxy / (canal_width * canal_height * centrum_length + 1e-8)
    centrum_to_process_ratio = centrum_length / (spinous_height + 1e-8)
    width_to_length_ratio = transverse_span / (centrum_length + 1e-8)

    all_points = lm
    global_centroid = all_points.mean(axis=0)

    dorsoventral_centroid_shift = abs(global_centroid[2] - centrum_centroid[2]) / (centrum_height + 1e-8)
    lateral_centroid_shift = abs(global_centroid[0] - centrum_centroid[0]) / (centrum_width + 1e-8)

    global_cov = np.cov(all_points.T)
    global_eigvals = np.linalg.eigvalsh(global_cov)
    elongation_index = (global_eigvals[2] - global_eigvals[1]) / (global_eigvals[2] + global_eigvals[1] + 1e-8)

    global_volume_proxy = np.prod(global_eigvals)
    global_surface_proxy = np.sum([np.linalg.norm(p - global_centroid) for p in all_points]) / len(all_points)
    compactness_global = global_volume_proxy / (global_surface_proxy ** 3 + 1e-8)

    features.extend([
        centrum_to_arch_ratio,
        centrum_to_process_ratio,
        width_to_length_ratio,
        dorsoventral_centroid_shift,
        lateral_centroid_shift,
        elongation_index,
        compactness_global
    ])

    centered = all_points - global_centroid

    mean_x, mean_y, mean_z = centered.mean(axis=0)
    std_x, std_y, std_z = centered.std(axis=0)

    skew_x = ((centered[:, 0] ** 3).mean()) / (std_x ** 3 + 1e-8)
    skew_y = ((centered[:, 1] ** 3).mean()) / (std_y ** 3 + 1e-8)
    skew_z = ((centered[:, 2] ** 3).mean()) / (std_z ** 3 + 1e-8)

    kurt_x = ((centered[:, 0] ** 4).mean()) / (std_x ** 4 + 1e-8)
    kurt_y = ((centered[:, 1] ** 4).mean()) / (std_y ** 4 + 1e-8)
    kurt_z = ((centered[:, 2] ** 4).mean()) / (std_z ** 4 + 1e-8)

    mad_x = np.median(np.abs(centered[:, 0] - np.median(centered[:, 0])))
    mad_y = np.median(np.abs(centered[:, 1] - np.median(centered[:, 1])))
    mad_z = np.median(np.abs(centered[:, 2] - np.median(centered[:, 2])))

    q25_x, q75_x = np.percentile(centered[:, 0], [25, 75])
    q25_y, q75_y = np.percentile(centered[:, 1], [25, 75])
    q25_z, q75_z = np.percentile(centered[:, 2], [25, 75])

    iqr_x = q75_x - q25_x
    iqr_y = q75_y - q25_y
    iqr_z = q75_z - q25_z

    iqr_ratio_xz = iqr_x / (iqr_z + 1e-8)
    iqr_ratio_yz = iqr_y / (iqr_z + 1e-8)

    features.extend([
        std_x, std_y, std_z,
        skew_x, skew_y, skew_z,
        kurt_x, kurt_y, kurt_z,
        mad_x, mad_y, mad_z,
        iqr_ratio_xz, iqr_ratio_yz
    ])

    return torch.tensor(features, dtype=torch.float32)


def extract_pairwise_distances(landmarks: torch.Tensor, n_components: int = 30) -> torch.Tensor:
    """
    Extract PCA-compressed pairwise landmark distances.

    Args:
        landmarks: torch.Tensor
            Landmark positions of shape (28, 3).
        n_components: int
            Number of PCA components to retain.

    Returns:
        torch.Tensor
            PCA feature vector of shape (n_components,).
    """
    lm = landmarks.cpu().numpy()

    distances = pdist(lm, metric='euclidean')

    median_dist = np.median(distances)
    distances_normalized = distances / (median_dist + 1e-8)

    if n_components > len(distances_normalized):
        padded = np.zeros(n_components)
        padded[:len(distances_normalized)] = distances_normalized
        return torch.tensor(padded, dtype=torch.float32)

    return torch.tensor(distances_normalized[:n_components], dtype=torch.float32)


def extract_deformation_features(coeffs: torch.Tensor) -> torch.Tensor:
    """
    Extract deformation field signature from Bernstein coefficients.

    Args:
        coeffs: torch.Tensor
            Bernstein coefficients of shape (d+1, d+1, d+1, 3).

    Returns:
        torch.Tensor
            Deformation feature vector of shape (15,).
    """
    c = coeffs.cpu().numpy()

    magnitudes = np.linalg.norm(c, axis=-1).flatten()

    disp_mean = magnitudes.mean()
    disp_std = magnitudes.std()
    disp_max = magnitudes.max()

    dir_x = c[..., 0].mean()
    dir_y = c[..., 1].mean()
    dir_z = c[..., 2].mean()

    aniso_xy = c[..., 0].std() / (c[..., 1].std() + 1e-8)
    aniso_yz = c[..., 1].std() / (c[..., 2].std() + 1e-8)
    aniso_xz = c[..., 0].std() / (c[..., 2].std() + 1e-8)

    d = coeffs.shape[0]
    max_grad = 0.0
    for i in range(d - 1):
        for j in range(d):
            for k in range(d):
                grad = np.linalg.norm(c[i+1, j, k] - c[i, j, k])
                max_grad = max(max_grad, grad)

    spatial_smoothness = max_grad

    total_displacement = np.linalg.norm(c)

    c_flat = c.reshape(-1, 3)
    cov = np.cov(c_flat.T)
    eigvals = np.linalg.eigvalsh(cov)

    sigma_1 = eigvals[2]
    sigma_2 = eigvals[1]
    sigma_ratio = sigma_1 / (sigma_2 + 1e-8)

    features = [
        disp_mean,
        disp_std,
        disp_max,
        dir_x,
        dir_y,
        dir_z,
        aniso_xy,
        aniso_yz,
        aniso_xz,
        spatial_smoothness,
        total_displacement,
        sigma_1,
        sigma_2,
        sigma_ratio,
        eigvals[0]
    ]

    return torch.tensor(features, dtype=torch.float32)


def extract_all_features(landmarks: torch.Tensor,
                        coeffs: torch.Tensor = None) -> torch.Tensor:
    """
    Extract full 90-dimensional feature vector.

    Args:
        landmarks: torch.Tensor
            Landmark positions of shape (28, 3).
        coeffs: torch.Tensor, optional
            Bernstein coefficients of shape (d+1, d+1, d+1, 3).
            If None, deformation features are set to zero.

    Returns:
        torch.Tensor
            Feature vector of shape (90,).
    """
    anatomical_features = extract_landmark_features(landmarks)

    pairwise_features = extract_pairwise_distances(landmarks, n_components=30)

    if coeffs is not None:
        deformation_features = extract_deformation_features(coeffs)
    else:
        deformation_features = torch.zeros(15, dtype=torch.float32)

    features = torch.cat([
        anatomical_features,
        pairwise_features,
        deformation_features
    ])

    return features


def normalize_features(features: torch.Tensor) -> torch.Tensor:
    """
    Normalize feature matrix to zero mean and unit variance.

    Args:
        features: torch.Tensor
            Feature matrix of shape (N, D).

    Returns:
        torch.Tensor
            Normalized features of shape (N, D).
    """
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True)

    std = torch.where(std < 1e-8, torch.ones_like(std), std)

    normalized = (features - mean) / std

    return normalized


def extract_landmarks_from_obj(obj_path: str, device: str = 'cpu') -> torch.Tensor:
    """
    Extract landmark positions from OBJ file with colored vertices.

    Args:
        obj_path: str
            Path to OBJ file.
        device: str
            Device for tensor.

    Returns:
        torch.Tensor
            Landmark positions of shape (28, 3).
    """
    landmarks = []

    with open(obj_path, 'r') as f:
        for line in f:
            data = line.split()
            if len(data) == 0:
                continue
            if data[0] == 'v' and len(data) >= 7:
                x, y, z = float(data[1]), float(data[2]), float(data[3])
                r, g, b = float(data[4]), float(data[5]), float(data[6])

                if (r, g, b) != (0.0, 0.0, 0.0):
                    landmarks.append([x, y, z])

    landmarks_array = np.array(landmarks, dtype=np.float32)
    return torch.from_numpy(landmarks_array).to(device)
