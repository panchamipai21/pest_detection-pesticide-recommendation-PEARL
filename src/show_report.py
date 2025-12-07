import json
from pathlib import Path

# ANSI color codes for CMD
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
RESET = "\033[0m"
BOLD = "\033[1m"

PROJECT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT / "models" / "classification_report.json"

def print_header(title):
    print(f"\n{BOLD}{MAGENTA}========== {title} =========={RESET}\n")

def main():
    if not REPORT_PATH.exists():
        print("❌ classification_report.json missing at:", REPORT_PATH)
        return

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    print_header("CLASSIFICATION REPORT")

    # Table Header
    print(
        f"{BOLD}{CYAN}"
        f"{'Label':<25} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}"
        f"{RESET}"
    )
    print("-" * 75)

    # Print each class row
    for label, stats in report.items():
        if label in ["accuracy", "macro avg", "weighted avg"]:
            # skip summary for now
            continue

        precision = stats.get("precision", 0)
        recall = stats.get("recall", 0)
        f1 = stats.get("f1-score", 0)
        support = int(stats.get("support", 0))

        print(
            f"{GREEN}{label:<25}{RESET}"
            f"{precision:<12.3f} {recall:<12.3f} {f1:<12.3f} {support:<10}"
        )

    # Print summary metrics
    print_header("SUMMARY")

    overall_acc = report.get("accuracy", 0)
    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})

    print(f"{YELLOW}Accuracy:       {overall_acc:.4f}{RESET}")
    print(f"{CYAN}Macro Avg F1:   {macro.get('f1-score', 0):.4f}{RESET}")
    print(f"{CYAN}Weighted Avg F1:{weighted.get('f1-score', 0):.4f}{RESET}")

    print("\n" + "-" * 75)
    print(f"{MAGENTA}End of Report{RESET}\n")

if __name__ == "__main__":
    main()
