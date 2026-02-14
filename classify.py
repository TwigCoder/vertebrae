import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score
import umap

from features import extract_all_features, normalize_features
from loader import load_obj, load_fitted_obj


def load_all_specimens(fitted_dir: str, template_path: str, device: str) -> Tuple[torch.Tensor, List[str]]:
    fitted_path = Path(fitted_dir)
    obj_files = sorted(fitted_path.glob('*_fitted.obj'))

    template_vertices, _, template_landmarks = load_obj(template_path, device)

    landmark_indices = []
    for lm in template_landmarks:
        distances = torch.norm(template_vertices - lm.unsqueeze(0), dim=1)
        landmark_indices.append(torch.argmin(distances).item())

    features_list = []
    names = []

    for obj_file in obj_files:
        vertices, _ = load_fitted_obj(str(obj_file), device)
        landmarks = vertices[landmark_indices]

        if landmarks.shape[0] != 28:
            continue

        features = extract_all_features(landmarks, coeffs=None)
        features_list.append(features)
        names.append(obj_file.stem.replace('_fitted', ''))

    return torch.stack(features_list), names


def hierarchical_clustering(embedding: np.ndarray, max_clusters: int, small_n_threshold: int) -> np.ndarray:
    Z = linkage(embedding, method='ward')
    n_samples = len(embedding)

    max_k = min(max_clusters, max(2, n_samples // 2)) if n_samples < small_n_threshold else min(max_clusters, n_samples)

    best_k = 2
    best_score = -1
    best_labels = None

    for k in range(2, max_k + 1):
        labels = fcluster(Z, k, criterion='maxclust')

        if len(np.unique(labels)) < 2:
            continue

        score = silhouette_score(embedding, labels)

        penalty = 0
        if n_samples < small_n_threshold:
            cluster_sizes = [np.sum(labels == label) for label in np.unique(labels)]
            n_singletons = sum(1 for size in cluster_sizes if size == 1)
            penalty = 0.1 * (n_singletons / k)

        adjusted_score = score - penalty

        if adjusted_score > best_score:
            best_score = adjusted_score
            best_k = k
            best_labels = labels

    return best_labels


def apply_phylogenetic_constraints(labels: np.ndarray, names: List[str]) -> np.ndarray:
    families = [name.split('_')[0] for name in names]
    family_to_indices = {}

    for i, family in enumerate(families):
        if family not in family_to_indices:
            family_to_indices[family] = []
        family_to_indices[family].append(i)

    constrained_labels = labels.copy()

    for family, indices in family_to_indices.items():
        if len(indices) > 1:
            cluster_assignments = [labels[i] for i in indices]
            most_common_cluster = Counter(cluster_assignments).most_common(1)[0][0]

            for idx in indices:
                constrained_labels[idx] = most_common_cluster

    return constrained_labels


def print_clustering_results(labels: np.ndarray, names: List[str], n_clusters: int):
    clusters = {}
    for i, name in enumerate(names):
        cluster_id = int(labels[i])
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(name)

    outliers = [c for c, members in clusters.items() if len(members) <= 2 and n_clusters > 3]
    regular_clusters = [c for c in clusters.keys() if c not in outliers]

    if outliers:
        print(f"\nOutliers ({sum(len(clusters[c]) for c in outliers)} specimens):")
        for cluster_id in sorted(outliers):
            for name in sorted(clusters[cluster_id]):
                print(f"  {name}")
        print()

    for cluster_id in sorted(regular_clusters):
        members = clusters[cluster_id]
        print(f"Cluster {cluster_id} ({len(members)} specimens):")
        for name in sorted(members):
            print(f"  {name}")
        print()


def classify_vertebrae(fitted_dir: str = 'fitted',
                      template_path: str = 'template.obj',
                      n_umap_components: int = 10,
                      max_clusters: int = 10,
                      apply_constraints: bool = True,
                      device: str = 'mps') -> Dict:
    features, names = load_all_specimens(fitted_dir, template_path, device)
    features_normalized = normalize_features(features)

    reducer = umap.UMAP(n_components=n_umap_components, n_neighbors=5, min_dist=0.1, random_state=42, metric='euclidean')
    embedding = reducer.fit_transform(features_normalized.cpu().numpy())

    labels = hierarchical_clustering(embedding, max_clusters, small_n_threshold=50)

    if apply_constraints:
        labels = apply_phylogenetic_constraints(labels, names)

    n_clusters = len(np.unique(labels))
    print_clustering_results(labels, names, n_clusters)

    return {'labels': labels, 'names': names, 'embedding': embedding, 'n_clusters': n_clusters}


if __name__ == '__main__':
    classify_vertebrae()
