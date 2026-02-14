import numpy as np
from scipy.cluster.hierarchy import linkage
from collections import defaultdict


def build_tree(dist_matrix: np.ndarray, method: str = 'ward') -> np.ndarray:
    """Build hierarchical clustering tree from distance matrix."""
    return linkage(dist_matrix[np.triu_indices(len(dist_matrix), k=1)], method=method)


def compute_stats(dist_matrix: np.ndarray, families: list) -> dict:
    """Compute phylogenetic signal statistics."""
    cord_idx = [i for i, f in enumerate(families) if f == 'Cordylidae']
    non_cord_idx = [i for i, f in enumerate(families) if f != 'Cordylidae']

    stats = {}

    if len(cord_idx) >= 2:
        within = []
        for i in range(len(cord_idx)):
            for j in range(i+1, len(cord_idx)):
                within.append(dist_matrix[cord_idx[i], cord_idx[j]])
        stats['within_mean'] = float(np.mean(within))
        stats['within_std'] = float(np.std(within))
    else:
        stats['within_mean'] = None
        stats['within_std'] = None

    if cord_idx and non_cord_idx:
        between = []
        for i in cord_idx:
            for j in non_cord_idx:
                between.append(dist_matrix[i, j])
        stats['between_mean'] = float(np.mean(between))
        stats['between_std'] = float(np.std(between))

        if stats['within_mean']:
            stats['ratio'] = stats['between_mean'] / stats['within_mean']
        else:
            stats['ratio'] = None
    else:
        stats['between_mean'] = None
        stats['between_std'] = None
        stats['ratio'] = None

    return stats
