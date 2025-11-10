"""
Task 1: PCA with 3D Visualization - BOTH Datasets Comparison
Runs Wine and IRIS datasets side-by-side for comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_wine, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

print("=" * 80)
print("Task 1: PCA 3D Visualization - COMPARING Wine vs IRIS Datasets")
print("=" * 80)


# ============================================================
# FUNCTION: Process dataset with PCA
# ============================================================
def process_dataset(X, y, dataset_name, feature_names, target_names):
    """Apply PCA and return results"""
    print(f"\n[Processing {dataset_name} Dataset]")
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}, Classes: {len(target_names)}")

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply PCA
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    variance_explained = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(variance_explained)

    print(
        f"  PC1: {variance_explained[0] * 100:.2f}%, PC2: {variance_explained[1] * 100:.2f}%, PC3: {variance_explained[2] * 100:.2f}%")
    print(f"  Total variance captured: {cumulative_variance[-1] * 100:.2f}%")

    return X_pca, variance_explained, cumulative_variance


# ============================================================
# LOAD BOTH DATASETS
# ============================================================
# Wine Dataset
wine = load_wine()
X_wine = wine.data
y_wine = wine.target
wine_features = wine.feature_names
wine_targets = wine.target_names

# IRIS Dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target
iris_features = iris.feature_names
iris_targets = iris.target_names

# ============================================================
# PROCESS BOTH DATASETS
# ============================================================
X_wine_pca, wine_var, wine_cum = process_dataset(
    X_wine, y_wine, "Wine", wine_features, wine_targets
)

X_iris_pca, iris_var, iris_cum = process_dataset(
    X_iris, y_iris, "IRIS", iris_features, iris_targets
)

# ============================================================
# CREATE SIDE-BY-SIDE 3D PLOTS
# ============================================================
print(f"\n[Creating Comparison Visualization]")

fig = plt.figure(figsize=(18, 8))

# -------- WINE PLOT (LEFT) --------
ax1 = fig.add_subplot(121, projection='3d')

wine_colors = ['red', 'green', 'blue']
wine_markers = ['o', 's', '^']

for i, (color, marker, name) in enumerate(zip(wine_colors, wine_markers, wine_targets)):
    mask = y_wine == i
    ax1.scatter(
        X_wine_pca[mask, 0],
        X_wine_pca[mask, 1],
        X_wine_pca[mask, 2],
        c=color,
        marker=marker,
        label=name,
        s=50,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )

ax1.set_xlabel(f'PC1 ({wine_var[0] * 100:.1f}%)', fontsize=11)
ax1.set_ylabel(f'PC2 ({wine_var[1] * 100:.1f}%)', fontsize=11)
ax1.set_zlabel(f'PC3 ({wine_var[2] * 100:.1f}%)', fontsize=11)
ax1.set_title(f'Wine Dataset\n13 features → 3 PCs ({wine_cum[-1] * 100:.1f}% variance)',
              fontsize=12, fontweight='bold')
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.view_init(elev=20, azim=45)

# -------- IRIS PLOT (RIGHT) --------
ax2 = fig.add_subplot(122, projection='3d')

iris_colors = ['purple', 'orange', 'cyan']
iris_markers = ['o', 's', '^']

for i, (color, marker, name) in enumerate(zip(iris_colors, iris_markers, iris_targets)):
    mask = y_iris == i
    ax2.scatter(
        X_iris_pca[mask, 0],
        X_iris_pca[mask, 1],
        X_iris_pca[mask, 2],
        c=color,
        marker=marker,
        label=name,
        s=50,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )

ax2.set_xlabel(f'PC1 ({iris_var[0] * 100:.1f}%)', fontsize=11)
ax2.set_ylabel(f'PC2 ({iris_var[1] * 100:.1f}%)', fontsize=11)
ax2.set_zlabel(f'PC3 ({iris_var[2] * 100:.1f}%)', fontsize=11)
ax2.set_title(f'IRIS Dataset\n4 features → 3 PCs ({iris_cum[-1] * 100:.1f}% variance)',
              fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.view_init(elev=20, azim=45)

plt.tight_layout()
plt.savefig('comparison_wine_vs_iris.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: comparison_wine_vs_iris.png")

# ============================================================
# CREATE COMPARISON TABLE
# ============================================================
print(f"\n{'=' * 80}")
print("COMPARISON SUMMARY")
print("=" * 80)
print(f"{'Metric':<30} | {'Wine Dataset':<20} | {'IRIS Dataset':<20}")
print("-" * 80)
print(f"{'Samples':<30} | {X_wine.shape[0]:<20} | {X_iris.shape[0]:<20}")
print(f"{'Original Features':<30} | {X_wine.shape[1]:<20} | {X_iris.shape[1]:<20}")
print(f"{'Classes':<30} | {len(wine_targets):<20} | {len(iris_targets):<20}")
print(f"{'PC1 Variance':<30} | {wine_var[0] * 100:.2f}%{'':<15} | {iris_var[0] * 100:.2f}%")
print(f"{'PC2 Variance':<30} | {wine_var[1] * 100:.2f}%{'':<15} | {iris_var[1] * 100:.2f}%")
print(f"{'PC3 Variance':<30} | {wine_var[2] * 100:.2f}%{'':<15} | {iris_var[2] * 100:.2f}%")
print(f"{'Total Variance (3 PCs)':<30} | {wine_cum[-1] * 100:.2f}%{'':<15} | {iris_cum[-1] * 100:.2f}%")
print(
    f"{'Dimensionality Reduction':<30} | {(1 - 3 / X_wine.shape[1]) * 100:.1f}%{'':<15} | {(1 - 3 / X_iris.shape[1]) * 100:.1f}%")
print("=" * 80)

# ============================================================
# SAVE DETAILED COMPARISON REPORT
# ============================================================
with open('comparison_report.txt', 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("Task 1: PCA 3D Visualization - COMPARISON REPORT\n")
    f.write("=" * 80 + "\n\n")

    f.write("WINE DATASET\n")
    f.write("-" * 40 + "\n")
    f.write(f"Samples: {X_wine.shape[0]}\n")
    f.write(f"Features: {X_wine.shape[1]} (chemical analysis)\n")
    f.write(f"Classes: {len(wine_targets)} wine cultivars\n")
    f.write(f"PC1 variance: {wine_var[0] * 100:.2f}%\n")
    f.write(f"PC2 variance: {wine_var[1] * 100:.2f}%\n")
    f.write(f"PC3 variance: {wine_var[2] * 100:.2f}%\n")
    f.write(f"Total variance: {wine_cum[-1] * 100:.2f}%\n")
    f.write(f"Reduction: {X_wine.shape[1]} → 3 ({(1 - 3 / X_wine.shape[1]) * 100:.1f}% smaller)\n\n")

    f.write("IRIS DATASET\n")
    f.write("-" * 40 + "\n")
    f.write(f"Samples: {X_iris.shape[0]}\n")
    f.write(f"Features: {X_iris.shape[1]} (flower measurements)\n")
    f.write(f"Classes: {len(iris_targets)} flower species\n")
    f.write(f"PC1 variance: {iris_var[0] * 100:.2f}%\n")
    f.write(f"PC2 variance: {iris_var[1] * 100:.2f}%\n")
    f.write(f"PC3 variance: {iris_var[2] * 100:.2f}%\n")
    f.write(f"Total variance: {iris_cum[-1] * 100:.2f}%\n")
    f.write(f"Reduction: {X_iris.shape[1]} → 3 ({(1 - 3 / X_iris.shape[1]) * 100:.1f}% smaller)\n\n")

    f.write("RECOMMENDATION\n")
    f.write("-" * 40 + "\n")
    f.write("Wine Dataset is RECOMMENDED for assignment because:\n")
    f.write("✓ More features (13 vs 4) - better demonstrates PCA power\n")
    f.write("✓ Greater dimensionality reduction (76.9% vs 25.0%)\n")
    f.write("✓ More realistic real-world application\n")
    f.write("✓ Still captures high variance with 3 components\n\n")
    f.write("IRIS Dataset advantages:\n")
    f.write("✓ Classic, well-known dataset\n")
    f.write("✓ Captures 99.5% variance (nearly perfect)\n")
    f.write("✓ Simpler to explain\n")
    f.write("✓ Very clear class separation\n")

print(f"  ✓ Saved: comparison_report.txt")

print(f"\n{'=' * 80}")
print("✓ TASK 1 COMPLETE - Both datasets processed successfully!")
print("  • comparison_wine_vs_iris.png - Side-by-side 3D plots")
print("  • comparison_report.txt - Detailed analysis")
print("=" * 80)

plt.show()