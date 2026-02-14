import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram


def plot_analysis(groups_data: dict, output_path: str = 'result.png'):
    """Generate dendrogram visualization for hierarchical clustering results."""
    n_groups = len(groups_data)
    fig, axes = plt.subplots(1, n_groups, figsize=(8*n_groups, 10))
    if n_groups == 1:
        axes = [axes]

    for idx, (group_name, data) in enumerate(groups_data.items()):
        ax = axes[idx]

        dendrogram(
            data['linkage'],
            labels=data['names'],
            leaf_rotation=90,
            leaf_font_size=8 if len(data['names']) < 20 else 6,
            ax=ax
        )

        ax.set_xlabel('Morphological Distance', fontsize=11)

        title_parts = [f"{group_name.capitalize()} (n={data['n']})"]

        stats = data['stats']
        if stats['ratio'] is not None:
            title_parts.append(f"Ratio: {stats['ratio']:.3f}")

        ax.set_title('\n'.join(title_parts), fontsize=12, pad=15)

        if stats['within_mean'] is not None:
            info_text = f"Within Cordylidae: {stats['within_mean']:.3f}"
            if stats['between_mean'] is not None:
                info_text += f"\nBetween families: {stats['between_mean']:.3f}"
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
