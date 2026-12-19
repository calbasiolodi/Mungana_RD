"""
End-to-End Reproducible Pipeline Runner.

Executes all 6 stages sequentially from clean repository-relative paths:
  python src/run_pipeline.py
"""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
STAGES = [
    "01_data_hygiene_audit.py",
    "02_stoichiometric_oxide_filter.py",
    "03_hierarchical_clustering_rd997.py",
    "04_train_xgboost_and_predict.py",
    "05_shap_beehive_analysis.py",
    "06_shap_partial_dependence_rd997.py",
]


def main() -> None:
    print("=" * 80)
    print("CHILLAGOE HIGH-As Cu-SULPHOSALT XGBOOST + SHAP PORTFOLIO PIPELINE")
    print("=" * 80)
    for stage in STAGES:
        script = SRC_DIR / stage
        print(f"\n>>> Running {stage} ...")
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            print(f"ERROR: {stage} exited with code {res.returncode}", file=sys.stderr)
            sys.exit(res.returncode)
    print("\n" + "=" * 80)
    print("ALL 6 PIPELINE STAGES COMPLETED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    main()
