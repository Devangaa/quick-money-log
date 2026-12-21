import json
from pathlib import Path

import joblib
import sklearn_crfsuite
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from sklearn_crfsuite import metrics

from features import sent2features

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw_examples.json"
LEARNED_PATH = BASE_DIR / "data" / "learned_examples.json"
TEST_PATH = BASE_DIR / "data" / "test_cases.json"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "crf_quicklog.joblib"

console = Console()

LABEL_STYLES = {
    "B-EXP": "bold #f87171",
    "I-EXP": "#fca5a5",
    "B-INC": "bold #4ade80",
    "I-INC": "#86efac",
    "B-AMT": "bold #facc15",
    "O": "dim #9ca3af",
}


def load_dataset(path: Path) -> tuple[list[list[dict]], list[list[str]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    X, y = [], []
    for idx, item in enumerate(raw_data):
        tokens = item["tokens"]
        labels = item["labels"]
        if len(tokens) != len(labels):
            raise ValueError(
                f"Jumlah tokens dan labels tidak sama di {path.name} baris ke-{idx}: "
                f"{len(tokens)} vs {len(labels)}"
            )
        X.append(sent2features(tokens))
        y.append(labels)
    return X, y


def _render_report(report: dict, labels: list[str], raw_count: int, learned_count: int):
    table = Table(
        box=box.SIMPLE_HEAD,
        border_style="#166534",
        header_style="bold #86efac",
        pad_edge=False,
    )
    table.add_column("Label", min_width=14)
    table.add_column("Precision", justify="right", min_width=10)
    table.add_column("Recall", justify="right", min_width=10)
    table.add_column("F1-Score", justify="right", min_width=10)
    table.add_column("Support", justify="right", min_width=9)

    for lbl in labels:
        row = report.get(lbl, {})
        style = LABEL_STYLES.get(lbl, "white")
        table.add_row(
            f"[{style}]{lbl}[/{style}]",
            f"{row.get('precision', 0.0):.3f}",
            f"{row.get('recall', 0.0):.3f}",
            f"[bold #f0fdf4]{row.get('f1-score', 0.0):.3f}[/bold #f0fdf4]",
            str(int(row.get("support", 0))),
        )

    table.add_section()
    acc = report.get("accuracy", 0.0)
    total_support = int(report.get("weighted avg", {}).get("support", 0))
    table.add_row(
        "[bold #4ade80]accuracy[/bold #4ade80]",
        "",
        "",
        f"[bold #4ade80]{acc:.3f}[/bold #4ade80]",
        str(total_support),
    )

    for avg_key in ("macro avg", "weighted avg"):
        row = report.get(avg_key, {})
        table.add_row(
            f"[#86efac]{avg_key}[/#86efac]",
            f"{row.get('precision', 0.0):.3f}",
            f"{row.get('recall', 0.0):.3f}",
            f"{row.get('f1-score', 0.0):.3f}",
            str(int(row.get("support", 0))),
        )

    console.print(
        Panel(
            table,
            title="[bold #22c55e]Evaluasi Model CRF  •  test_cases.json[/bold #22c55e]",
            title_align="left",
            border_style="#16a34a",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    total_train = raw_count + learned_count
    console.print(
        f"  [bold #4ade80]✔[/bold #4ade80] [#d1d5db]Data latih:[/#d1d5db] [bold #f0fdf4]{total_train}[/bold #f0fdf4] kalimat "
        f"[dim #9ca3af](raw: {raw_count}, learned: {learned_count})[/dim #9ca3af]  "
        f"[dim #22c55e]•[/dim #22c55e]  [#d1d5db]Model tersimpan:[/#d1d5db] [#86efac]{MODEL_PATH.name}[/#86efac]"
    )


def train_and_save(verbose: bool = True) -> sklearn_crfsuite.CRF:
    X_train, y_train = load_dataset(TRAIN_PATH)
    raw_count = len(X_train)
    learned_count = 0

    if LEARNED_PATH.exists():
        X_learned, y_learned = load_dataset(LEARNED_PATH)
        learned_count = len(X_learned)
        X_train.extend(X_learned)
        y_train.extend(y_learned)

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(crf, MODEL_PATH)

    if verbose and TEST_PATH.exists():
        X_test, y_test = load_dataset(TEST_PATH)
        y_pred = crf.predict(X_test)
        labels = list(crf.classes_)
        report = metrics.flat_classification_report(
            y_test, y_pred, labels=labels, digits=3, output_dict=True
        )
        _render_report(report, labels, raw_count, learned_count)

    return crf


def main():
    train_and_save(verbose=True)


if __name__ == "__main__":
    main()
