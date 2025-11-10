import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import csv
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- CONFIG ----------------
DATA_ROOT = Path("data/lfw-crop")
FACES_DIR = DATA_ROOT / "faces"
LISTS_DIR = DATA_ROOT / "lists"

CLASSIFIER = "logreg"
RANDOM_STATE = 42
VARIANCE_GRID = [0.80, 0.85, 0.90, 0.95, 0.97, 0.99]


# ----------------------------------------


def load_image(path: Path) -> np.ndarray:
    """Load a grayscale face image and flatten it to 1D vector."""
    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.float32).reshape(-1) / 255.0
    return arr


def parse_line(line: str, faces_dir: Path, label: int):
    """Parse pair line and return image paths + label."""
    parts = line.strip().split()

    if len(parts) != 2:
        return None

    # Format: full_name1 full_name2
    # e.g., "Abdullah_Gul_0001 Abdullah_Gul_0006"
    name1_full, name2_full = parts
    img1 = faces_dir / f"{name1_full}.pgm"
    img2 = faces_dir / f"{name2_full}.pgm"

    if img1.exists() and img2.exists():
        return img1, img2, label
    else:
        return None


def load_pairs_from_list(list_same, list_diff, faces_dir):
    """Load image pairs and labels from *_same.txt and *_diff.txt."""
    X, y = [], []
    skipped = 0

    # Load same-person pairs (label = 1)
    with open(list_same, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():  # Skip empty lines
                parsed = parse_line(line, faces_dir, label=1)
                if parsed:
                    img1, img2, label = parsed
                    X.append(np.concatenate([load_image(img1), load_image(img2)]))
                    y.append(label)
                else:
                    skipped += 1

    # Load different-person pairs (label = 0)
    with open(list_diff, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():  # Skip empty lines
                parsed = parse_line(line, faces_dir, label=0)
                if parsed:
                    img1, img2, label = parsed
                    X.append(np.concatenate([load_image(img1), load_image(img2)]))
                    y.append(label)
                else:
                    skipped += 1

    if skipped > 0:
        print(f"⚠️  Skipped {skipped} missing pairs in {list_same.name}/{list_diff.name}")

    return np.array(X), np.array(y)


def train_eval_with_pca(Xtr, ytr, Xte, yte, variance_keep: float) -> tuple:
    """Train logistic regression with PCA-reduced features."""
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    pca = PCA(n_components=variance_keep, svd_solver="full", random_state=RANDOM_STATE)
    Xtr_p = pca.fit_transform(Xtr_s)
    Xte_p = pca.transform(Xte_s)

    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(Xtr_p, ytr)
    preds = clf.predict(Xte_p)
    acc = accuracy_score(yte, preds)

    return acc, pca.n_components_


def main():
    print("=== LFWcrop Face Verification (Instructor Protocol) ===")

    # DEBUG: Check dataset structure
    print(f"\n[DEBUG] Checking dataset structure...")
    print(f"  Faces directory: {FACES_DIR}")
    print(f"  Lists directory: {LISTS_DIR}")

    if not FACES_DIR.exists():
        print(f"❌ ERROR: Faces directory does not exist: {FACES_DIR}")
        return

    if not LISTS_DIR.exists():
        print(f"❌ ERROR: Lists directory does not exist: {LISTS_DIR}")
        return

    # Check what images exist
    face_files = list(FACES_DIR.glob("*.pgm"))
    print(f"\n[DEBUG] Found {len(face_files)} .pgm files in faces/")
    if face_files:
        print(f"[DEBUG] Sample image files:")
        for img in face_files[:5]:
            print(f"  {img.name}")
    else:
        print("❌ ERROR: NO IMAGES FOUND! Please download the LFW dataset images.")
        return

    # Check what list files exist
    train_same_files = sorted(LISTS_DIR.glob("*train_same.txt"))
    train_diff_files = sorted(LISTS_DIR.glob("*train_diff.txt"))
    test_same_files = sorted(LISTS_DIR.glob("*test_same.txt"))
    test_diff_files = sorted(LISTS_DIR.glob("*test_diff.txt"))

    print(f"\n[DEBUG] Found {len(train_same_files)} training splits")
    print(f"[DEBUG] Found {len(test_same_files)} testing splits")

    # Sample a list file to see format
    if train_same_files:
        sample_list = train_same_files[0]
        print(f"\n[DEBUG] Sample lines from {sample_list.name}:")
        with open(sample_list, "r") as f:
            for i, line in enumerate(f):
                if i < 3 and line.strip():
                    print(f"  {line.strip()}")
                if i >= 3:
                    break

    print("\n" + "=" * 60)

    X_train, y_train, X_test, y_test = [], [], [], []

    # Load all splits
    print("\nLoading data...")
    for same, diff in tqdm(zip(train_same_files, train_diff_files), total=len(train_same_files),
                           desc="Loading training pairs"):
        Xp, yp = load_pairs_from_list(same, diff, FACES_DIR)
        if Xp.size > 0:
            X_train.append(Xp)
            y_train.append(yp)

    for same, diff in tqdm(zip(test_same_files, test_diff_files), total=len(test_same_files),
                           desc="Loading testing pairs"):
        Xp, yp = load_pairs_from_list(same, diff, FACES_DIR)
        if Xp.size > 0:
            X_test.append(Xp)
            y_test.append(yp)

    # Check if we loaded any data
    if not X_train:
        print("\n❌ ERROR: No training data loaded!")
        print("This means the image filenames don't match what's in the list files.")
        print("\nTroubleshooting:")
        print("1. Check if image files exist in:", FACES_DIR)
        print("2. Check the naming format matches between .txt files and .pgm files")
        print("3. Look at the sample lines above and compare with actual image names")
        return

    if not X_test:
        print("\n❌ ERROR: No test data loaded!")
        return

    X_train = np.vstack(X_train)
    y_train = np.concatenate(y_train)
    X_test = np.vstack(X_test)
    y_test = np.concatenate(y_test)

    print(f"\n✓ Successfully loaded data!")
    print(f"  Training pairs: {X_train.shape[0]} (shape: {X_train.shape})")
    print(f"  Testing pairs: {X_test.shape[0]} (shape: {X_test.shape})")

    # Baseline (no PCA)
    print("\n" + "=" * 60)
    print("[Baseline (no PCA)]")
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_train)
    Xte_s = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(Xtr_s, y_train)
    preds = clf.predict(Xte_s)
    baseline_acc = accuracy_score(y_test, preds)
    print(f"Baseline accuracy: {baseline_acc:.4f}")

    # PCA @ 97%
    print("\n[PCA @ 97% variance]")
    acc_97, ncomp_97 = train_eval_with_pca(X_train, y_train, X_test, y_test, 0.97)
    print(f"Accuracy: {acc_97:.4f} | Components kept: {ncomp_97}")

    # PCA @ 95%
    print("\n[PCA @ 95% variance]")
    acc_95, ncomp_95 = train_eval_with_pca(X_train, y_train, X_test, y_test, 0.95)
    print(f"Accuracy: {acc_95:.4f} | Components kept: {ncomp_95}")

    # Sweep for plots
    results = []
    print("\n[Sweep variance → accuracy/components]")
    for v in VARIANCE_GRID:
        acc, ncomp = train_eval_with_pca(X_train, y_train, X_test, y_test, v)
        results.append({"variance_kept": v, "n_components": int(ncomp), "accuracy": float(acc)})
        print(f"  keep={int(v * 100)}% → acc={acc:.4f}, comps={ncomp}")

    # Save results
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["variance_kept", "n_components", "accuracy"])
        writer.writeheader()
        writer.writerows(results)
    print("\n✓ Saved: results.csv")

    # Plot 1: Variance vs Accuracy
    vks = [r["variance_kept"] for r in results]
    accs = [r["accuracy"] for r in results]
    plt.figure(figsize=(10, 6))
    plt.plot([vk * 100 for vk in vks], accs, marker="o", linewidth=2, markersize=8)
    plt.xlabel("Variance kept (%)", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Variance kept vs Accuracy", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig("fig_variance_vs_accuracy.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: fig_variance_vs_accuracy.png")

    # Plot 2: Variance vs Components
    comps = [r["n_components"] for r in results]
    plt.figure(figsize=(10, 6))
    plt.plot([vk * 100 for vk in vks], comps, marker="o", linewidth=2, markersize=8, color='green')
    plt.xlabel("Variance kept (%)", fontsize=12)
    plt.ylabel("# Components kept", fontsize=12)
    plt.title("Variance kept vs # Components", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.savefig("fig_variance_vs_components.png", dpi=150, bbox_inches='tight')
    print("✓ Saved: fig_variance_vs_components.png")

    print("\n" + "=" * 60)
    print("=== Summary ===")
    print(f"Baseline (no PCA): {baseline_acc:.4f}")
    print(f"PCA 97%: {acc_97:.4f} | components: {ncomp_97}")
    print(f"PCA 95%: {acc_95:.4f} | components: {ncomp_95}")
    print("\n✓ Results saved to CSV and PNGs.")
    print("\nDone! 🎉")


if __name__ == "__main__":
    main()