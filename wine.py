"""
Task 1: PCA with 3D Visualization
Dataset: Wine Dataset (178 samples, 13 features, 3 classes)
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ============================================================
# STEP 1: Load the Wine Dataset
# ============================================================
print("=" * 60)
print("Task 1: PCA 3D Visualization - Wine Dataset")
print("=" * 60)

wine = load_wine()
X = wine.data  # Features (178 samples × 13 features)
y = wine.target  # Labels (3 wine classes: 0, 1, 2)
feature_names = wine.feature_names
target_names = wine.target_names

print(f"\n[Dataset Info]")
print(f"  Samples: {X.shape[0]}")
print(f"  Features: {X.shape[1]}")
print(f"  Classes: {len(target_names)} - {target_names}")
print(f"  Feature names: {feature_names[:3]}... (showing first 3)")

# ============================================================
# STEP 2: Standardize the Data
# ============================================================
print(f"\n[Preprocessing]")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"  ✓ Data standardized (mean=0, std=1)")

# ============================================================
# STEP 3: Apply PCA to Reduce to 3 Components
# ============================================================
print(f"\n[Applying PCA]")
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# Variance explained by each component
variance_explained = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(variance_explained)

print(f"  ✓ Reduced from {X.shape[1]} to 3 dimensions")
print(f"\n  Variance explained by each component:")
for i, var in enumerate(variance_explained, 1):
    print(f"    PC{i}: {var * 100:.2f}%")
print(f"  Total variance captured: {cumulative_variance[-1] * 100:.2f}%")

# ============================================================
# STEP 4: Create 3D Scatter Plot
# ============================================================
print(f"\n[Creating 3D Visualization]")

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')

# Color map for 3 classes
colors = ['red', 'green', 'blue']
markers = ['o', 's', '^']

# Plot each class separately
for i, (color, marker, name) in enumerate(zip(colors, markers, target_names)):
    mask = y == i
    ax.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        X_pca[mask, 2],
        c=color,
        marker=marker,
        label=f'{name} (Class {i})',
        s=60,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )

# Labels and title
ax.set_xlabel(f'PC1 ({variance_explained[0] * 100:.1f}% variance)', fontsize=12, labelpad=10)
ax.set_ylabel(f'PC2 ({variance_explained[1] * 100:.1f}% variance)', fontsize=12, labelpad=10)
ax.set_zlabel(f'PC3 ({variance_explained[2] * 100:.1f}% variance)', fontsize=12, labelpad=10)
ax.set_title('Wine Dataset - PCA 3D Visualization\n(13 features → 3 principal components)',
             fontsize=14, fontweight='bold', pad=20)

# Legend
ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

# Grid
ax.grid(True, alpha=0.3)

# Viewing angle for better visualization
ax.view_init(elev=20, azim=45)

# Save the plot
plt.tight_layout()
plt.savefig('wine_pca_3d_plot.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: wine_pca_3d_plot.png")

# ============================================================
# STEP 5: Save Results to Text File
# ============================================================
with open('wine_results.txt', 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("Task 1: Wine Dataset - PCA Results\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Dataset Information:\n")
    f.write(f"  - Samples: {X.shape[0]}\n")
    f.write(f"  - Original Features: {X.shape[1]}\n")
    f.write(f"  - Classes: {len(target_names)}\n")
    f.write(f"  - Class Names: {', '.join(target_names)}\n\n")

    f.write(f"PCA Results:\n")
    f.write(f"  - Reduced to: 3 principal components\n")
    f.write(f"  - PC1 variance explained: {variance_explained[0] * 100:.2f}%\n")
    f.write(f"  - PC2 variance explained: {variance_explained[1] * 100:.2f}%\n")
    f.write(f"  - PC3 variance explained: {variance_explained[2] * 100:.2f}%\n")
    f.write(f"  - Total variance captured: {cumulative_variance[-1] * 100:.2f}%\n\n")

    f.write(f"Feature Names (Original 13 features):\n")
    for i, name in enumerate(feature_names, 1):
        f.write(f"  {i}. {name}\n")

print(f"  ✓ Saved: wine_results.txt")

# ============================================================
# STEP 6: Display the Plot
# ============================================================
print(f"\n{'=' * 60}")
print("Summary:")
print(f"  • Original dimensions: {X.shape[1]}")
print(f"  • Reduced dimensions: 3")
print(f"  • Variance captured: {cumulative_variance[-1] * 100:.2f}%")
print(f"  • Dimensionality reduction: {(1 - 3 / X.shape[1]) * 100:.1f}%")
print(f"\n✓ Task 1 Complete! Check wine_pca_3d_plot.png")
print("=" * 60)

plt.show()