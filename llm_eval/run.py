import json
import uuid
from datetime import datetime
from pathlib import Path

import yaml

from . import providers
from .score import score, make_judge


def run(path, out_dir="runs"):

    with open(path) as f:
        cfg = yaml.safe_load(f)

    judge_model = cfg.get("judge_model")
    judge_fn = make_judge(judge_model, providers.call)

    run_dir = Path(out_dir) / f"{datetime.now():%Y-%m-%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    detail = (run_dir / "results.jsonl").open("w")

    by_category = {}
    thresholds = {}
    for case in cfg["cases"]:
        category = case.get("name")
        model, scorer = case["model"], case["scorer"]
        by_category.setdefault(category, [0, 0])
        thresholds[category] = case.get("threshold", 1.0)
        for i, ex in enumerate(case["examples"], 1):
            by_category[category][1] += 1
            output, err = None, None
            try:
                output = providers.call(model, ex["prompt"])
                ok, note = score(scorer, ex.get("expected", ""), output, judge_fn=judge_fn)
            except Exception as e:
                ok, note, err = False, f"error: {e}", str(e)
            by_category[category][0] += ok
            detail.write(json.dumps({
                "category": category, "index": i, "name": ex.get("name", f"#{i}"),
                "model": model, "scorer": scorer, "prompt": ex["prompt"],
                "expected": ex.get("expected", ""), "output": output,
                "passed": bool(ok), "note": note, "error": err,
            }) + "\n")
    detail.close()

    total = sum(t for _, t in by_category.values())
    passed = sum(p for p, _ in by_category.values())

    def category_acc(category):
        p, t = by_category[category]
        return p / t if t else 0.0

    # a category passes if its accuracy meets its threshold
    # the run passes if all do
    cat_pass = {category: category_acc(category) >= thresholds[category] for category in by_category}
    run_ok = all(cat_pass.values())

    summary = {
        "eval_file": str(path), "judge_model": judge_model,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total": total, "passed": passed, "run_passed": run_ok,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "categories": {
            category: {
                "passed": p, "total": t, "accuracy": round(category_acc(category), 4),
                "threshold": thresholds[category], "ok": cat_pass[category],
            }
            for category, (p, t) in by_category.items()
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nllm-eval-lite — {path}")
    print(f"{'Category':<20}{'Accuracy':<10}{'Threshold':<11}{'Passed':<8}{'Total':<7}Status")
    for category, (p, t) in by_category.items():
        acc, thr, ok = category_acc(category), thresholds[category], cat_pass[category]
        status = "PASS" if ok else "FAIL"
        print(f"{category:<20}{acc:<10.0%}{thr:<11.0%}{p:<8}{t:<7}{status}")

    print(f"\n{passed}/{total} examples passed ({summary['accuracy']:.0%}). "
          f"Run: {'PASS' if run_ok else 'FAIL'}")
    print(f"Detail: {run_dir}/ (results.jsonl, summary.json)")
    return run_ok
