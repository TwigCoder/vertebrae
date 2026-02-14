from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
from typing import List, Dict
from scipy import stats
from scipy.linalg import inv, det
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.append(str(Path(__file__).parent.parent))

from load import load_dataset
from morph import procrustes_align, extract_features
from tree import build_tree, compute_stats
from plot import plot_analysis


def encode_position(position: str) -> int:
    """Convert position string to integer code."""
    if position.startswith('C'):
        return 0
    elif position.startswith('T'):
        return 1
    elif position.startswith('L'):
        return 2
    return 3


def extract_species_name(full_name: str) -> str:
    """Extract species name from full specimen identifier."""
    parts = full_name.split('_')
    if len(parts) >= 3:
        base = f"{parts[0]}_{parts[1]}_{parts[2]}"
        base = base.split('-')[0]
        return base
    return full_name.split('-')[0] if '-' in full_name else full_name


def true_manova(X: np.ndarray, positions: np.ndarray, species_codes: np.ndarray) -> Dict:
    """Perform multivariate ANOVA with position and species effects using Wilks Lambda."""
    n_samples, n_features = X.shape
    n_species = len(np.unique(species_codes))
    n_positions = len(np.unique(positions))

    grand_mean = X.mean(axis=0)

    H_position = np.zeros((n_features, n_features))
    for p in np.unique(positions):
        mask = positions == p
        n_p = mask.sum()
        if n_p > 0:
            pos_mean = X[mask].mean(axis=0)
            dev = (pos_mean - grand_mean).reshape(-1, 1)
            H_position += n_p * (dev @ dev.T)

    H_species = np.zeros((n_features, n_features))
    for s in np.unique(species_codes):
        mask = species_codes == s
        n_s = mask.sum()
        if n_s > 0:
            spec_mean = X[mask].mean(axis=0)
            dev = (spec_mean - grand_mean).reshape(-1, 1)
            H_species += n_s * (dev @ dev.T)

    E = np.zeros((n_features, n_features))
    for i in range(n_samples):
        pos_mean = X[positions == positions[i]].mean(axis=0)
        spec_mean = X[species_codes == species_codes[i]].mean(axis=0)
        residual = X[i] - pos_mean - spec_mean + grand_mean
        dev = residual.reshape(-1, 1)
        E += dev @ dev.T

    reg = 1e-6
    E_reg = E + reg * np.eye(n_features)

    E_inv = inv(E_reg)

    wilks_position = det(E_reg) / det(E_reg + H_position)
    wilks_species = det(E_reg) / det(E_reg + H_species)

    df1_pos = n_positions - 1
    df1_spec = n_species - 1
    df2 = n_samples - n_species - n_positions + 1

    if wilks_position > 0 and wilks_position < 1:
        F_position = ((1 - wilks_position) / wilks_position) * (df2 / df1_pos)
        p_position = 1 - stats.f.cdf(F_position, df1_pos * n_features, df2 * n_features)
    else:
        F_position = 0
        p_position = 1

    if wilks_species > 0 and wilks_species < 1:
        F_species = ((1 - wilks_species) / wilks_species) * (df2 / df1_spec)
        p_species = 1 - stats.f.cdf(F_species, df1_spec * n_features, df2 * n_features)
    else:
        F_species = 0
        p_species = 1

    X_corrected = X.copy()
    for p in np.unique(positions):
        mask = positions == p
        if mask.any():
            pos_mean = X[mask].mean(axis=0)
            X_corrected[mask] = X[mask] - pos_mean + grand_mean

    return {
        'F_position': F_position,
        'p_position': p_position,
        'wilks_position': wilks_position,
        'F_species': F_species,
        'p_species': p_species,
        'wilks_species': wilks_species,
        'features_corrected': X_corrected
    }


def main():
    script_dir = Path(__file__).parent.parent.parent
    dataset_dir = script_dir / 'dataset' / 'meshes'

    specimens = load_dataset(str(dataset_dir), device='mps')

    features_list = []
    species_list = []
    position_list = []
    family_list = []

    for spec in specimens:
        aligned, _ = procrustes_align([spec['landmarks']])
        features = extract_features(aligned[0])
        species_name = extract_species_name(spec['name'])

        features_list.append(features)
        species_list.append(species_name)
        position_list.append(encode_position(spec['position']))
        family_list.append(spec['family'])

    X = np.array(features_list)
    species = np.array(species_list)
    positions = np.array(position_list)
    families = np.array(family_list)

    unique_species = np.unique(species)
    species_codes = np.array([np.where(unique_species == s)[0][0] for s in species])

    manova_results = true_manova(X, positions, species_codes)

    X_corrected = manova_results['features_corrected']

    if len(unique_species) < 2:
        return

    n_components = min(len(unique_species) - 1, X_corrected.shape[1])

    lda = LinearDiscriminantAnalysis(n_components=n_components)
    X_lda = lda.fit_transform(X_corrected, species_codes)

    species_means_lda = np.array([X_lda[species_codes == s].mean(axis=0) for s in np.unique(species_codes)])

    dist_matrix = np.zeros((len(unique_species), len(unique_species)))
    for i in range(len(unique_species)):
        for j in range(i + 1, len(unique_species)):
            dist = np.linalg.norm(species_means_lda[i] - species_means_lda[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist

    linkage_mat = build_tree(dist_matrix)

    species_to_family = {}
    for i, sp in enumerate(unique_species):
        mask = species == sp
        species_to_family[sp] = families[mask][0]

    family_list = [species_to_family[sp] for sp in unique_species]
    stats_result = compute_stats(dist_matrix, family_list)

    print(f"Ratio: {stats_result['ratio']:.3f}")

    result = {
        'linkage': linkage_mat,
        'names': list(unique_species),
        'families': family_list,
        'n': len(unique_species),
        'stats': stats_result
    }

    output_path = Path(__file__).parent / 'manova.png'
    plot_analysis({'Species (MANOVA)': result}, str(output_path))


if __name__ == '__main__':
    main()
