from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
from typing import List, Dict

sys.path.append(str(Path(__file__).parent.parent))

from load import load_dataset, group_by_anatomical
from morph import procrustes_align, extract_features, compute_distance_matrix
from tree import build_tree, compute_stats
from plot import plot_analysis


def extract_species_name(full_name: str) -> str:
    """Extract species name from full specimen identifier."""
    parts = full_name.split('_')
    if len(parts) >= 3:
        base = f"{parts[0]}_{parts[1]}_{parts[2]}"
        base = base.split('-')[0]
        return base
    return full_name.split('-')[0] if '-' in full_name else full_name


def combine_by_species(specimens: List[Dict], group_name: str = None) -> List[Dict]:
    """Aggregate specimens by species and compute mean features."""
    species_groups = defaultdict(list)

    for spec in specimens:
        species_name = extract_species_name(spec['name'])
        species_groups[species_name].append(spec)

    combined = []
    for species_name, specs in species_groups.items():
        aligned, _ = procrustes_align([s['landmarks'] for s in specs])
        features_list = [extract_features(lm, group_name) for lm in aligned]
        avg_features = np.mean(features_list, axis=0)

        combined.append({
            'name': species_name,
            'family': specs[0]['family'],
            'features': avg_features
        })

    return combined


def build_consensus_species_tree(position_trees: Dict, method: str = 'median') -> tuple:
    """Build consensus tree by combining distances across vertebral positions."""
    all_species = set()
    for tree_data in position_trees.values():
        all_species.update(tree_data['names'])

    all_species = sorted(list(all_species))
    n = len(all_species)

    species_to_idx = {sp: i for i, sp in enumerate(all_species)}

    distance_lists = defaultdict(list)

    for pos_name, tree_data in position_trees.items():
        name_to_local = {name: i for i, name in enumerate(tree_data['names'])}
        local_features = np.array([tree_data['features'][name_to_local[name]]
                                   for name in tree_data['names']])

        for sp1 in tree_data['names']:
            for sp2 in tree_data['names']:
                if sp1 >= sp2:
                    continue
                i = species_to_idx[sp1]
                j = species_to_idx[sp2]
                li = name_to_local[sp1]
                lj = name_to_local[sp2]

                dist = np.linalg.norm(local_features[li] - local_features[lj])
                distance_lists[(i, j)].append(dist)

    consensus_dist = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in distance_lists:
                dists = distance_lists[(i, j)]

                if method == 'median':
                    consensus_dist[i, j] = np.median(dists)
                else:
                    consensus_dist[i, j] = np.mean(dists)

                consensus_dist[j, i] = consensus_dist[i, j]

    max_dist = consensus_dist.max() * 2 if consensus_dist.max() > 0 else 1.0
    for i in range(n):
        for j in range(n):
            if i != j and consensus_dist[i, j] == 0:
                consensus_dist[i, j] = max_dist

    families = []
    for sp in all_species:
        for tree_data in position_trees.values():
            if sp in tree_data['names']:
                idx = tree_data['names'].index(sp)
                families.append(tree_data['families'][idx])
                break

    return consensus_dist, all_species, families


def main():
    script_dir = Path(__file__).parent.parent.parent
    dataset_dir = script_dir / 'dataset' / 'meshes'

    specimens = load_dataset(str(dataset_dir), device='mps')
    grouped = group_by_anatomical(specimens)

    position_trees = {}

    for group_name in ['cervical', 'thoracic', 'lumbar']:
        if group_name not in grouped or len(grouped[group_name]) < 3:
            continue

        combined = combine_by_species(grouped[group_name], group_name)

        names = [s['name'] for s in combined]
        families = [s['family'] for s in combined]
        features = np.array([s['features'] for s in combined])

        dist_matrix = compute_distance_matrix(features, method='euclidean')
        linkage = build_tree(dist_matrix)
        stats = compute_stats(dist_matrix, families)

        position_trees[group_name] = {
            'linkage': linkage,
            'names': names,
            'families': families,
            'features': features,
            'stats': stats
        }

    consensus_dist, consensus_names, consensus_families = build_consensus_species_tree(position_trees, method='median')
    consensus_linkage = build_tree(consensus_dist)
    consensus_stats = compute_stats(consensus_dist, consensus_families)

    consensus_result = {
        'linkage': consensus_linkage,
        'names': consensus_names,
        'families': consensus_families,
        'n': len(consensus_names),
        'stats': consensus_stats
    }

    species_output = Path(__file__).parent / 'species.png'
    plot_analysis({'Species': consensus_result}, str(species_output))


if __name__ == '__main__':
    main()
