"""Generate experiment plots from persisted run artifacts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bilevel_sci_agent.core.failure_analyzer import FailureAnalyzer
from bilevel_sci_agent.memory.state_store import InnerLoopRecord


@dataclass(frozen=True)
class ScorePoint:
    step: int
    score: float
    passed: bool
    trial_index: int


@dataclass(frozen=True)
class HarnessScore:
    harness_id: str
    best_score: float
    passed: bool
    inner_trials: int


@dataclass(frozen=True)
class MethodPoint:
    method: str
    best_score: float
    cost: float


PLOT_FILENAMES = {
    "score_curve": "score_curve.png",
    "failure_distribution": "failure_distribution.png",
    "harness_comparison": "harness_comparison.png",
    "cost_vs_score": "cost_vs_score.png",
}


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        records.append(json.loads(text))
    return records


def load_inner_records(path: Path | str) -> list[InnerLoopRecord]:
    return [InnerLoopRecord.model_validate(item) for item in load_jsonl(path)]


def load_results_csv(path: Path | str) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        return []
    with file_path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_leaderboard_evaluations(run_dir: Path | str) -> list[dict[str, Any]]:
    leaderboard = Path(run_dir) / "outer" / "leaderboard.json"
    if not leaderboard.is_file():
        return []
    payload = json.loads(leaderboard.read_text(encoding="utf-8"))
    evaluations = payload.get("evaluations") or []
    return evaluations if isinstance(evaluations, list) else []


def load_run_metrics(run_dir: Path | str) -> dict[str, Any]:
    metrics_path = Path(run_dir) / "metrics.json"
    if not metrics_path.is_file():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def extract_score_curve(inner_trials: list[dict[str, Any]] | list[InnerLoopRecord]) -> list[ScorePoint]:
    points: list[ScorePoint] = []
    for step, record in enumerate(_as_record_dicts(inner_trials), start=1):
        verification = record.get("verification") or {}
        score = verification.get("score")
        if score is None:
            continue
        points.append(
            ScorePoint(
                step=step,
                score=float(score),
                passed=bool(verification.get("passed", False)),
                trial_index=int(record.get("trial_index", step - 1)),
            )
        )
    return points


def extract_cumulative_best(points: list[ScorePoint]) -> list[float]:
    best_values: list[float] = []
    running = float("-inf")
    for point in points:
        running = max(running, point.score)
        best_values.append(running)
    return best_values


def extract_failure_counts(inner_trials: list[dict[str, Any]] | list[InnerLoopRecord]) -> dict[str, int]:
    records = _as_inner_records(inner_trials)
    if not records:
        return {}
    summary = FailureAnalyzer().summarize(records)
    if not summary.by_category:
        failed = summary.failed_trials
        if failed:
            return {"FAILED": failed}
        return {"SUCCESS": summary.total_trials}
    return dict(summary.by_category)


def extract_harness_scores(run_dir: Path | str, inner_trials: list[dict[str, Any]] | list[InnerLoopRecord]) -> list[HarnessScore]:
    evaluations = load_leaderboard_evaluations(run_dir)
    if evaluations:
        rows: list[HarnessScore] = []
        for item in evaluations:
            harness = item.get("harness") or {}
            rows.append(
                HarnessScore(
                    harness_id=str(harness.get("harness_id", "unknown")),
                    best_score=float(item.get("best_score", 0.0)),
                    passed=bool(item.get("passed", False)),
                    inner_trials=int(item.get("inner_trials", 0)),
                )
            )
        return rows

    points = extract_score_curve(inner_trials)
    if not points:
        return []
    best = max(point.score for point in points)
    passed = any(point.passed for point in points)
    return [
        HarnessScore(
            harness_id="inner_run",
            best_score=best,
            passed=passed,
            inner_trials=len(points),
        )
    ]


def extract_method_points(results_csv: list[dict[str, Any]]) -> list[MethodPoint]:
    points: list[MethodPoint] = []
    for row in results_csv:
        method = str(row.get("method", "unknown"))
        try:
            best_score = float(row.get("best_score", 0.0))
            cost = float(row.get("cost", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        points.append(MethodPoint(method=method, best_score=best_score, cost=cost))
    return points


def generate_all_plots(
    *,
    run_dir: Path | str | None = None,
    comparison_csv: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Generate all standard plots and return output paths."""
    _require_matplotlib()
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")

    resolved_run_dir = Path(run_dir).resolve() if run_dir is not None else None
    resolved_output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (resolved_run_dir / "plots" if resolved_run_dir is not None else Path("plots").resolve())
    )
    resolved_output.mkdir(parents=True, exist_ok=True)

    inner_trials: list[dict[str, Any]] = []
    outer_trials: list[dict[str, Any]] = []
    results_rows: list[dict[str, Any]] = []
    run_metrics: dict[str, Any] = {}

    if resolved_run_dir is not None:
        inner_trials = load_jsonl(resolved_run_dir / "inner_trials.jsonl")
        outer_trials = load_jsonl(resolved_run_dir / "outer_trials.jsonl")
        run_metrics = load_run_metrics(resolved_run_dir)

    if comparison_csv is not None:
        results_rows = load_results_csv(comparison_csv)
    elif resolved_run_dir is not None:
        sibling = resolved_run_dir.parent / "results.csv"
        if sibling.is_file():
            results_rows = load_results_csv(sibling)

    outputs: dict[str, Path] = {}
    outputs["score_curve"] = plot_score_curve(
        inner_trials,
        resolved_output / PLOT_FILENAMES["score_curve"],
    )
    outputs["failure_distribution"] = plot_failure_distribution(
        inner_trials,
        resolved_output / PLOT_FILENAMES["failure_distribution"],
    )
    outputs["harness_comparison"] = plot_harness_comparison(
        resolved_run_dir,
        inner_trials,
        outer_trials,
        resolved_output / PLOT_FILENAMES["harness_comparison"],
    )
    outputs["cost_vs_score"] = plot_cost_vs_score(
        results_rows,
        run_metrics,
        resolved_output / PLOT_FILENAMES["cost_vs_score"],
    )
    return outputs


def plot_score_curve(inner_trials: list[dict[str, Any]] | list[InnerLoopRecord], output_path: Path | str) -> Path:
    _require_matplotlib()
    import matplotlib.pyplot as plt

    points = extract_score_curve(inner_trials)
    path = Path(output_path)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not points:
        ax.text(0.5, 0.5, "No inner trial scores found", ha="center", va="center")
        ax.set_axis_off()
    else:
        steps = [point.step for point in points]
        scores = [point.score for point in points]
        best_curve = extract_cumulative_best(points)
        ax.plot(steps, scores, marker="o", label="Trial score")
        ax.plot(steps, best_curve, linestyle="--", marker="s", label="Best so far")
        ax.set_xlabel("Trial step")
        ax.set_ylabel("Score")
        ax.set_title("Inner-loop score curve")
        ax.set_ylim(bottom=0.0, top=1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_failure_distribution(inner_trials: list[dict[str, Any]] | list[InnerLoopRecord], output_path: Path | str) -> Path:
    _require_matplotlib()
    import matplotlib.pyplot as plt

    counts = extract_failure_counts(inner_trials)
    path = Path(output_path)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not counts:
        ax.text(0.5, 0.5, "No inner trials found", ha="center", va="center")
        ax.set_axis_off()
    else:
        labels = list(counts.keys())
        values = [counts[label] for label in labels]
        ax.bar(labels, values, color="#4C78A8")
        ax.set_xlabel("Failure category")
        ax.set_ylabel("Count")
        ax.set_title("Failure distribution")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_harness_comparison(
    run_dir: Path | str | None,
    inner_trials: list[dict[str, Any]] | list[InnerLoopRecord],
    outer_trials: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    _require_matplotlib()
    import matplotlib.pyplot as plt

    rows = extract_harness_scores(run_dir or Path("."), inner_trials)
    path = Path(output_path)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not rows:
        label = f"{len(outer_trials)} outer trials" if outer_trials else "No harness evaluations"
        ax.text(0.5, 0.5, label, ha="center", va="center")
        ax.set_axis_off()
    else:
        labels = [row.harness_id for row in rows]
        scores = [row.best_score for row in rows]
        colors = ["#59A14F" if row.passed else "#E15759" for row in rows]
        ax.bar(labels, scores, color=colors)
        ax.set_xlabel("Harness")
        ax.set_ylabel("Best score")
        ax.set_title("Harness comparison")
        ax.set_ylim(bottom=0.0, top=1.05)
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cost_vs_score(
    results_rows: list[dict[str, Any]],
    run_metrics: dict[str, Any],
    output_path: Path | str,
) -> Path:
    _require_matplotlib()
    import matplotlib.pyplot as plt

    points = extract_method_points(results_rows)
    path = Path(output_path)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    if points:
        for point in points:
            ax.scatter(point.cost, point.best_score, s=80)
            ax.annotate(point.method, (point.cost, point.best_score), textcoords="offset points", xytext=(4, 4), fontsize=8)
    elif run_metrics.get("best_score") is not None:
        cost = float(run_metrics.get("cost_estimate", 0.0) or 0.0)
        score = float(run_metrics["best_score"])
        ax.scatter([cost], [score], s=100, color="#F28E2B")
        ax.annotate(run_metrics.get("mode", "run"), (cost, score), textcoords="offset points", xytext=(4, 4))
    else:
        ax.text(0.5, 0.5, "No comparison CSV or run metrics found", ha="center", va="center")
        ax.set_axis_off()

    if points or run_metrics.get("best_score") is not None:
        ax.set_xlabel("Estimated cost")
        ax.set_ylabel("Best score")
        ax.set_title("Cost vs score")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0.0, top=1.05)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _as_record_dicts(records: list[dict[str, Any]] | list[InnerLoopRecord]) -> list[dict[str, Any]]:
    if not records:
        return []
    first = records[0]
    if isinstance(first, InnerLoopRecord):
        return [record.model_dump(mode="json") for record in records]  # type: ignore[union-attr]
    return records  # type: ignore[return-value]


def _as_inner_records(records: list[dict[str, Any]] | list[InnerLoopRecord]) -> list[InnerLoopRecord]:
    if not records:
        return []
    first = records[0]
    if isinstance(first, InnerLoopRecord):
        return records  # type: ignore[return-value]
    return [InnerLoopRecord.model_validate(item) for item in records]


def _require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "matplotlib is required for plotting. Install with: pip install 'bilevel-sci-agent[viz]'"
        ) from exc
