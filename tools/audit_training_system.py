"""Reconcile training declarations and source ownership; not GPU acceptance."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/guides/TRAINING_SYSTEM_CENSUS.md"
DATA = ROOT / "docs/reference/validation/TRAINING_SYSTEM_CENSUS.json"


def _source(path):
    return (ROOT / path).read_text(encoding="utf-8")


def _assignment(tree, name):
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return node.value
    raise ValueError(f"Declaration missing: {name}")


def _class_hooks(path):
    tree = ast.parse(_source(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name.endswith("ArchHandler"))
    hooks = {node.name: {"source": path, "line": node.lineno}
             for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return cls.name, hooks


def collect():
    sys.path.insert(0, str(ROOT / "backend"))
    from api import arch_capabilities as cap
    from api.param_defaults import (TRAINING_DEFAULTS, VAE_TRAINING_DEFAULTS, TAGGER_TRAINING_DEFAULTS,
                                    STYLE_TRAINING_DEFAULTS, CAPTIONER_TRAINING_DEFAULTS)

    registry_path = "backend/core/training/arch/__init__.py"
    registry = _assignment(ast.parse(_source(registry_path)), "ARCH_REGISTRY")
    arches = sorted(ast.literal_eval(key) for key in registry.keys)
    if set(arches) != cap.TRAINING_DECLARED_ARCHS:
        raise ValueError("Registry/capability architecture mismatch")
    base_path = "backend/core/training/arch/base_arch.py"
    _, base = _class_hooks(base_path)
    records = {}
    hook_names = ("load_components", "encode_prompt", "vae_encode", "train_step", "sample",
                  "setup_block_swap", "setup_attention_backend", "depth_blocks", "repa_tap",
                  "resolve_wiring", "validate_runtime_latent")
    for arch in arches:
        path = f"backend/core/training/arch/{arch}.py"
        cls, hooks = _class_hooks(path)
        records[arch] = {
            "handler": cls, "source": path,
            "execution_loop": {"yue2": "core.training.ops.yue2_ops.train_abc_ar_loop",
                               "ace_music": "core.training.ops.ace_music_ops.train_plan_loop"}.get(
                arch, "core.training.base_trainer.BaseTrainer.train"),
            "methods": {method: {"refusal": cap.TRAINING_UNSUPPORTED.get(arch, {}).get(method),
                "features": {feature: cap.training_feature_unsupported_reason(arch, feature, method)
                             for feature in sorted(cap.TRAINING_FEATURE_PARAMS)},
                "required_values": cap.training_required_values(arch, method),
                "advisories": cap.training_feature_advisories(arch, method)}
                for method in cap.TRAINING_METHODS},
            "hooks": {name: {**(hooks.get(name) or base[name]), "native_override": name in hooks}
                      for name in hook_names},
            "sample_optional_params": cap.TRAINING_SAMPLE_SUPPORTED_PARAMS[arch],
            "sample_note": cap.TRAINING_SAMPLE_NOTES.get(arch),
            "cfg_null_stage": cap.CFG_NULL_STAGE_BY_ARCH[arch],
        }

    roots = ("backend/core/training", "backend/core/models", "backend/core/tagger", "backend/core/style_encoder",
             "backend/core/captioner", "backend/core/adapters", "frontend/src/components/training")
    candidates = {path for root in roots for path in (ROOT / root).rglob("*.py")}
    candidates |= set((ROOT / "frontend/src/components/training").rglob("*.tsx"))
    candidates |= set((ROOT / "frontend/src/components/training").rglob("*.ts"))
    candidates |= {ROOT / path for path in ("backend/core/models/common/quantization_catalog.py", "backend/core/models/common/int8_runtime_quantize.py",
                   "backend/core/models/minimax_h3/__init__.py", "backend/core/models/minimax_h3/hybrid_constants.py",
                   "backend/core/models/minimax_h3/hybrid_spec.py", "backend/api/__init__.py", "backend/api/routes.py", "backend/api/arch_capabilities.py",
                   "backend/api/training_presets.py", "frontend/src/utils/api.ts") if (ROOT / path).is_file()}
    refs = {key: [] for key in TRAINING_DEFAULTS}
    hashes = {}
    duplicates = []
    for path in sorted(candidates):
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        hashes[relative] = sha256(source.encode()).hexdigest()
        identifiers = set(re.findall(r"[A-Za-z_]\w*", source))
        for key in identifiers & refs.keys():
            refs[key].append(relative)
        if path.suffix == ".py" and (relative.startswith("backend/core/training/") or relative.startswith("backend/api/")):
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.Dict):
                    continue
                seen = set()
                for key in node.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, (str, int)):
                        if key.value in seen:
                            duplicates.append({"source": relative, "line": key.lineno, "key": key.value})
                        seen.add(key.value)
    hashes["backend/api/param_defaults.py"] = sha256(_source("backend/api/param_defaults.py").encode()).hexdigest()
    defaults = {key: {"default": value, "declared_feature_groups": sorted(
                    feature for feature, keys in cap.TRAINING_FEATURE_PARAMS.items() if key in keys),
                    "static_reference_candidates": refs[key]}
                for key, value in TRAINING_DEFAULTS.items()}
    standalone = {
        "vae_decoder": {"source": "backend/core/training/vae/vae_trainer.py", "defaults_count": len(VAE_TRAINING_DEFAULTS)},
        "tagger": {"source": "backend/core/tagger/tagger_trainer.py", "defaults_count": len(TAGGER_TRAINING_DEFAULTS)},
        "style": {"source": "backend/core/style_encoder/style_trainer.py", "defaults_count": len(STYLE_TRAINING_DEFAULTS)},
        "captioner": {"source": "backend/core/captioner/trainer.py", "defaults_count": len(CAPTIONER_TRAINING_DEFAULTS)},
    }
    return {"schema_version": 1, "standalone": standalone, "evidence": "declarations and source only; static references include comments and other architectures",
            "architectures": records, "feature_params": cap.TRAINING_FEATURE_PARAMS,
            "defaults": defaults, "duplicate_literal_dict_keys": duplicates,
            "source_sha256": hashes}


def render(data):
    architectures = data["architectures"]
    methods = ("lora", "relora", "full_finetune", "controlnet")
    lines = ["# Training system census", "",
        "この表は実際の registry・能力宣言・ソース所有者から生成します。",
        "許可宣言は動作・数値一致・公式重みでの GPU 検証の証明ではありません。",
        "モデル固有の構造、optimizer、dtype、目的関数などの実行時制約は別途適用されます。",
        "未記載 feature は UI 能力表では許可扱いです。default の静的参照はコメントや他モデルも含み、消費の証明には使えません。", "",
        f"- 学習 handler: {len(architectures)} / 中央 training defaults: {len(data['defaults'])}",
        f"- 能力 feature group: {len(data['feature_params'])} / group に含まれない defaults: {sum(not row['declared_feature_groups'] for row in data['defaults'].values())}",
        "- 全 defaults・method 別拒否理由・必須値・advisory・hook の出典・静的候補・source SHA は [JSON](../reference/validation/TRAINING_SYSTEM_CENSUS.json) を参照。",
        "- 更新: repo venv Python で `tools/audit_training_system.py --write`、照合は `--check`。", "",
        "## Training methods and conditioning", "",
        "○ は method の拒否宣言なし、× は明示拒否です。全組合せの動作承認ではありません。", "",
        "| Architecture | LoRA | ReLoRA | Full | Control | CFG null stage | Hook source |",
        "|---|---|---|---|---|---|---|"]
    for arch, row in architectures.items():
        marks = ["×" if row["methods"][method]["refusal"] else "○" for method in methods]
        lines.append(f"| {arch} | {' | '.join(marks)} | {row['cfg_null_stage'] or 'none'} | [handler](../../{row['source']}) |")
    lines += ["", "## Feature declarations", "",
        "各セルは L/R/F/C（LoRA/ReLoRA/Full/Control）。○ は feature の拒否宣言なし、× は拒否、— は method 自体を拒否。",
        "refiner/partition/TE/swap 等の構造・checkpoint・optimizer 制約は JSON の必須値/advisory と実行時 guard も参照。", ""]
    names = list(architectures)
    for start in range(0, len(names), 7):
        group = names[start:start + 7]
        lines += ["| Feature | " + " | ".join(group) + " |", "|---|" + "---|" * len(group)]
        for feature in sorted(data["feature_params"]):
            cells = []
            for arch in group:
                row = architectures[arch]
                cells.append("".join("—" if row["methods"][method]["refusal"] else
                    "×" if row["methods"][method]["features"][feature] else "○" for method in methods))
            lines.append(f"| {feature} | {' | '.join(cells)} |")
        lines.append("")
    lines += ["## Standalone trainers", "", "中央 defaults 数は設定面の棚卸しで、全値の動作検証件数ではありません。", "",
              "| Surface | Defaults | Owner |", "|---|---|---|"]
    for name, row in data["standalone"].items():
        lines.append(f"| {name} | {row['defaults_count']} | [trainer](../../{row['source']}) |")
    lines += ["", "## Shared and native ownership", "",
        "| Boundary | Owner and reason |",
        "|---|---|",
        "| API/defaults/admission | param_defaults, arch_capabilities, training_config, train_runner: shared transport/policy; native per-run guards retain structure/precision constraints. |",
        "| YuE2 ABC | Native train_abc_ar_loop: masked causal-LM tokens, no diffusion timesteps/latents; LoRA and dense-BF16 planner Full use its own loop. |",
        "| ACE Music plan | Native train_plan_loop: masked causal-LM plan tokens on the LM alone; plan-stage LoRA and full finetune (LM overlay checkpoint); shares ops/token_lm_loop.py with YuE2. |",
        "| Lifecycle | BaseTrainer: data/bucket/cache, MNT/GAS, shared loss helpers, optimizer scheduling, OOM/save/resume/sample/metrics; native hooks provide tensor/objective semantics. |",
        "| Parameters/artifacts | Training adapters: method × architecture ownership; architecture-neutral adapter algebra/capability lives in core/adapters. |",
        "| Geometry/conditioning/objective | ArchHandler + native ops: image/video/audio, RGB/latent/token, text encoder and timestep conventions differ; do not flatten these contracts. |",
        "| VAE training | Standalone VaeTrainer: train decoder/optional encoder, cannot inherit a diffusion encoder path that intentionally uses no_grad. |",
        "| Tagger/style/captioner | Standalone trainers: classification/embedding/text objectives, different data and checkpoint contracts; share lifecycle helpers where semantics match. |",
        "", "Full lifecycle findings, CPU measurements and GPU queue are recorded in the linked audit; this generated census is a drift detector, not a substitute for semantic review.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = collect()
    outputs = {DATA: json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", REPORT: render(data)}
    for path, content in outputs.items():
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        elif not path.is_file() or path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Stale training census: {path.relative_to(ROOT)}")
    print(json.dumps({"architectures": len(data["architectures"]), "defaults": len(data["defaults"]),
                      "features": len(data["feature_params"]), "duplicate_dict_keys": data["duplicate_literal_dict_keys"]}))


if __name__ == "__main__":
    main()
