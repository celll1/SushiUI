"""Render an exhaustive defaults census without importing the training/CUDA stack."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ROOT / "backend/api/param_defaults.py"
REVIEW = ROOT / "docs/guides/IRIS_3B_TRAINING_OPTION_REVIEW.json"
REPORT = ROOT / "docs/guides/IRIS_3B_TRAINING_OPTION_CENSUS.md"


def training_defaults():
    source = DEFAULTS.read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(isinstance(target, ast.Name) and target.id == "TRAINING_DEFAULTS" for target in targets):
            continue
        if not isinstance(node.value, ast.Dict):
            raise ValueError("TRAINING_DEFAULTS must remain an explicit dictionary for this audit")
        result = {}
        for key, value in zip(node.value.keys, node.value.values):
            name = ast.literal_eval(key)
            if not isinstance(name, str):
                raise ValueError("Training defaults require explicit string keys")
            if name in result:
                raise ValueError(f"Duplicate training default: {name}")
            result[name] = " ".join(ast.get_source_segment(source, value).split())
        return result, sha256(ast.get_source_segment(source, node.value).encode()).hexdigest()
    raise ValueError("TRAINING_DEFAULTS not found")


def references(keys):
    candidates = list((ROOT / "backend/core/training").rglob("*.py"))
    candidates += list((ROOT / "backend/core/models/iris_3b").glob("*.py"))
    candidates += [ROOT / "backend/api/routes.py", ROOT / "backend/api/arch_capabilities.py",
                   ROOT / "frontend/src/components/training/TrainingConfig.tsx"]
    result = {key: [] for key in keys}
    for path in sorted(set(candidates)):
        relative = path.relative_to(ROOT).as_posix()
        identifiers = set(re.findall(r"[A-Za-z_]\w*", path.read_text(encoding="utf-8")))
        for key in identifiers.intersection(keys):
            result[key].append(relative)
    return result


def link(path):
    return f"[{path}](../../{path})"


def render():
    defaults, digest = training_defaults()
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    if not isinstance(review, dict):
        raise ValueError("Training review must be keyed by option name")
    unknown = set(review) - set(defaults)
    if unknown:
        raise ValueError(f"Review contains removed defaults: {sorted(unknown)}")
    for key, item in review.items():
        if set(item) != {"status", "evidence", "scope"} or not (ROOT / item["evidence"]).is_file():
            raise ValueError(f"Invalid review evidence: {key}")
    refs = references(set(defaults))
    counts = Counter(review.get(key, {}).get("status", "未個別評価") for key in defaults)
    lines = ["# Iris-3B training option census", "",
             "本表は `TRAINING_DEFAULTS` の全項目を列挙する途中監査です。",
             "静的参照候補は他 architecture の分岐も含み、Iris で実行される証拠ではありません。",
             "「CPU 一部検証」「GPU 一部検証」とも記載した subset の証拠であり、全値・全組合せの対応宣言ではありません。",
             "未個別評価の項目は未完了の評価・実装作業です。個別 GPU 検証と API／owner UI acceptance は別 gate です。", "",
             f"- 全 defaults: {len(defaults)}", *[f"- {status}: {count}" for status, count in sorted(counts.items())],
             f"- Defaults declaration SHA-256: `{digest}`", "",
             "再生成: repo venv Python で `tools/audit_iris_3b_training_options.py --write`。",
             "照合: 同じ command の `--check`。review JSON に根拠と検証範囲を明記してから更新します。", "",
             "| Option | 中央 default | 評価・証拠・検証範囲 | 静的参照候補 |",
             "|---|---|---|---|"]
    for key, default in defaults.items():
        item = review.get(key)
        evaluation = "未個別評価"
        if item:
            evaluation = f"{item['status']}: {link(item['evidence'])}<br>{item['scope']}"
        paths = sorted(refs[key], key=lambda path: ("iris_3b" not in path, "base_trainer" not in path, path))
        candidates = "<br>".join(link(path) for path in paths[:2]) or "候補なし（要調査）"
        default = default.replace("|", "\\|").replace("`", "&#96;")
        lines.append(f"| `{key}` | `{default}` | {evaluation} | {candidates} |")
    return "\n".join(lines) + "\n", counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, counts = render()
    if args.write:
        REPORT.write_text(report, encoding="utf-8")
    elif not REPORT.is_file() or REPORT.read_text(encoding="utf-8") != report:
        raise SystemExit("Iris training census is stale; review changed defaults/evidence and regenerate")
    print(json.dumps(dict(counts), ensure_ascii=True))


if __name__ == "__main__":
    main()
