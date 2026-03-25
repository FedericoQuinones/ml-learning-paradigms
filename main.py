"""
Machine Learning Engine - Three Learning Paradigms
===================================================
Runs three types of machine learning:
  1. Supervised     - Classification/Regression with CSV datasets
  2. Unsupervised   - Clustering and PCA with CSV datasets
  3. Reinforcement  - Q-Learning in GridWorld

Usage:
  python3 main.py           -> Run all three models
  python3 main.py super     -> Supervised only
  python3 main.py unsuper   -> Unsupervised only
  python3 main.py reinf     -> Reinforcement only
"""

import sys
import os

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def ensure_datasets():
    """Generate datasets if the folder is empty."""
    csv_files = [f for f in os.listdir(DATASETS_DIR) if f.endswith(".csv")]
    if not csv_files:
        print("  No datasets found. Generating sample datasets...\n")
        from generate_datasets import main as gen_main
        gen_main()


def main():
    banner = """
╔══════════════════════════════════════════════════════════╗
║       MACHINE LEARNING ENGINE - 3 PARADIGMS              ║
╠══════════════════════════════════════════════════════════╣
║  1. Supervised Learning     (Classification/Regression)  ║
║  2. Unsupervised Learning   (Clustering/PCA)             ║
║  3. Reinforcement Learning  (Q-Learning)                 ║
╚══════════════════════════════════════════════════════════╝
"""
    print(banner)

    args = sys.argv[1:] if len(sys.argv) > 1 else ["all"]
    mode = args[0].lower()

    run_super = mode in ("all", "super", "supervised", "1")
    run_unsuper = mode in ("all", "unsuper", "unsupervised", "2")
    run_reinf = mode in ("all", "reinf", "reinforcement", "3")

    if not any([run_super, run_unsuper, run_reinf]):
        print("Usage: python3 main.py [super|unsuper|reinf|all]")
        sys.exit(1)

    # Ensure datasets exist before running supervised/unsupervised
    if run_super or run_unsuper:
        os.makedirs(DATASETS_DIR, exist_ok=True)
        ensure_datasets()

    if run_super:
        from supervised import main as supervised_main
        supervised_main()

    if run_unsuper:
        from unsupervised import main as unsupervised_main
        unsupervised_main()

    if run_reinf:
        from reinforcement import main as reinforcement_main
        reinforcement_main()

    print("\n" + "=" * 60)
    print("  EXECUTION SUMMARY")
    print("=" * 60)
    if run_super:
        print("  [OK] Supervised     - Datasets analyzed with RandomForest")
    if run_unsuper:
        print("  [OK] Unsupervised   - KMeans/DBSCAN clustering + PCA")
    if run_reinf:
        print("  [OK] Reinforcement  - Q-Learning in GridWorld trained")
    print("=" * 60)


if __name__ == "__main__":
    main()
