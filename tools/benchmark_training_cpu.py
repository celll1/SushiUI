"""Synthetic, image-free concept-plan CPU comparison against a committed source."""

import argparse
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def compare(baseline_ref, repeats):
    sys.path.insert(0, str(ROOT / "backend"))
    from core.training import concept_batch_order as order
    source = subprocess.run(["git", "show", f"{baseline_ref}:backend/core/training/concept_batch_order.py"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    baseline = dict(vars(order))
    names = {"_caption_matches", "_classification", "build_concept_batch_plan"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Baseline must provide the historical concept-plan functions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<committed-concept-baseline>", "exec"), baseline)
    dataset = SimpleNamespace(unique_id="synthetic-cpu")
    specs = (
        ("natural_language_aliases", 3200, dict(match_natural_language=True,
            caption_aliases={f"concept{i}": [f"person{i}", f"alias{i}"] for i in range(64)}), 4),
        ("long_single_concept", 12000, dict(focus_batches=1), 1),
    )
    results = []
    for name, count, options, batch_size in specs:
        config = order.ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, **options))
        items = [(dict(image_path=f"synthetic-{i}.png", width=512, height=512,
                       raw_caption=f"A person{i%72} beside a tree, alias{(i+5)%75}",
                       is_tags_format=name != "natural_language_aliases",
                       tag_data=[dict(tag="shared", category="Character")] if name != "natural_language_aliases" else None),
                  dataset) for i in range(count)]
        times = {"before": [], "after": []}
        proofs = set()
        for repeat in range(repeats):
            functions = [("before", baseline["build_concept_batch_plan"]), ("after", order.build_concept_batch_plan)]
            for label, function in functions if repeat % 2 == 0 else reversed(functions):
                fixture = deepcopy(items)
                started = time.perf_counter()
                plan = function(fixture, batch_size, config, 2, 43)
                times[label].append(time.perf_counter() - started)
                proof = dict(state=plan.state(config, 43, None), labels=plan.labels, replay=plan.replay,
                             paths=[[item["image_path"] for item, _ in batch] for batch in plan.batches])
                proofs.add(sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest())
        if len(proofs) != 1:
            raise AssertionError(f"Plan or resume identity changed: {name}")
        medians = {key: statistics.median(value) for key, value in times.items()}
        results.append(dict(case=name, items=count, batch_size=batch_size, seconds=times, median_seconds=medians,
                            reduction_percent=100 * (1 - medians["after"] / medians["before"]),
                            exact_digest=next(iter(proofs))))
    return dict(baseline_ref=baseline_ref, synthetic_only=True, image_reads=0,
                scope="CPU concept-plan construction only; not training iteration or GPU speed", results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    result = compare(args.baseline_ref, args.repeats)
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
