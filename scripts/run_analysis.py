from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from customer_churn.analysis import run_all

if __name__ == "__main__":
    result = run_all(ROOT)
    print(f"Analysis report: {result['report']}")
    print(f"Rows checked: {result['quality']['rows']}; duplicate rows preserved: {result['quality']['exact_duplicate_rows_beyond_first']}")
    print(f"Selected model: {result['model']['model']} ({result['model']['feature_set']})")
    print(f"Held-out PR-AUC: {result['model']['test_metrics_at_selected_threshold']['pr_auc']:.3f}")
