"""The training capability tables must cover every trainable architecture, and
the training form must read them instead of re-deriving them from arch names.

Two defects motivated this file, both of the same shape -- a per-architecture
fact spelled out in the UI and then never revisited when an architecture was
added:

1. `TrainingConfig.tsx`'s base-model filter had one `useState` per architecture
   for five of the thirteen in `ARCH_REGISTRY`. A model of any other
   architecture was shown only because no checkbox governed it; the filter was
   simply blind to lens/ideogram4/minit2i/krea2/ltx2/acestep/minimax_h3/
   sensenova.
2. The Block Swap section was once rendered for architectures whose handlers
   could not consume it. SenseNova now has a branch-aware consumer; SD1.5 and
   SDXL remain declared unsupported.

Both are now backend declarations (`TRAINING_FEATURE_UNSUPPORTED`,
`ARCH_DISPLAY_NAMES`) that the form reads. What this file fixes is the
COVERAGE: that the declarations know about every architecture the registry
does, and that the mechanisms which refuse at runtime are declared.

Run with:
    venv/Scripts/python.exe -m pytest backend/tests/training_capability_test.py -v
"""

import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from api.arch_capabilities import (  # noqa: E402
    ARCH_DISPLAY_NAMES,
    TRAINING_DECLARED_ARCHS,
    TRAINING_FEATURE_LABELS,
    TRAINING_FEATURE_PARAMS,
    TRAINING_FEATURE_UNSUPPORTED,
    TRAINING_METHODS,
    TRAINING_SAMPLE_NOTES,
    TRAINING_SAMPLE_SUPPORTED_PARAMS,
    TRAINING_UNSUPPORTED,
    training_feature_unsupported_reason,
)

ARCH_DIR = BACKEND / "core" / "training" / "arch"
TRAINING_CONFIG_TSX = REPO / "frontend" / "src" / "components" / "training" / "TrainingConfig.tsx"


def _arch_source(arch: str) -> str:
    return (ARCH_DIR / f"{arch}.py").read_text(encoding="utf-8")


def _method_body(source: str, name: str) -> str:
    """The body of `def <name>(` up to the next top-level-in-class `def`."""
    match = re.search(rf"\n    def {name}\(.*?(?=\n    def |\Z)", source, re.S)
    assert match, f"{name} not found"
    return match.group(0)


def _top_level_function_body(source: str, name: str) -> str:
    match = re.search(rf"\ndef {name}\(.*?(?=\ndef |\Z)", source, re.S)
    assert match, f"{name} not found"
    return match.group(0)


def test_declared_archs_match_the_arch_registry():
    """The coverage invariant. `TRAINING_DECLARED_ARCHS` restates ARCH_REGISTRY's
    keys because arch_capabilities cannot import the trainer package; this is
    what keeps the restatement honest."""
    from core.training.arch import ARCH_REGISTRY

    assert set(ARCH_REGISTRY) == set(TRAINING_DECLARED_ARCHS)


def test_every_declared_arch_has_a_display_name():
    """The architecture filter labels itself from this map."""
    missing = sorted(TRAINING_DECLARED_ARCHS - set(ARCH_DISPLAY_NAMES))
    assert missing == [], f"no display name for {missing}"


def test_tables_only_name_known_archs_features_and_methods():
    assert set(TRAINING_UNSUPPORTED) <= set(TRAINING_DECLARED_ARCHS)
    assert set(TRAINING_FEATURE_UNSUPPORTED) <= set(TRAINING_DECLARED_ARCHS)
    assert set(TRAINING_FEATURE_LABELS) == set(TRAINING_FEATURE_PARAMS)
    for arch, features in TRAINING_FEATURE_UNSUPPORTED.items():
        for feature, entry in features.items():
            assert feature in TRAINING_FEATURE_PARAMS, (arch, feature)
            assert entry["reason"].strip()
            assert set(entry.get("methods", TRAINING_METHODS)) <= set(TRAINING_METHODS)
    assert set(TRAINING_SAMPLE_SUPPORTED_PARAMS) == set(TRAINING_DECLARED_ARCHS)
    assert set(TRAINING_SAMPLE_NOTES) <= set(TRAINING_DECLARED_ARCHS)


def test_block_swap_refusals_are_declared():
    """An arch handler whose setup_block_swap raises must say so in the table --
    otherwise the form offers a control whose run is refused."""
    for arch in sorted(TRAINING_DECLARED_ARCHS):
        body = _method_body(_arch_source(arch), "setup_block_swap")
        if "raise NotImplementedError" not in body:
            continue
        assert training_feature_unsupported_reason(arch, "block_swap"), (
            f"arch/{arch}.py's setup_block_swap raises but block_swap is not "
            f"declared unsupported for it")


def test_sampling_refusals_are_declared():
    for arch in sorted(TRAINING_DECLARED_ARCHS):
        body = _method_body(_arch_source(arch), "sample")
        ops_path = ARCH_DIR.parent / "ops" / f"{arch}_ops.py"
        delegated_body = ""
        if "generate_sample(" in body and ops_path.exists():
            delegated_body = _top_level_function_body(
                ops_path.read_text(encoding="utf-8"), "generate_sample")
        implementation = body + delegated_body
        delegated_doc = ""
        if delegated_body:
            doc = re.search(r'\)\s*(?:->.*?)?:\s*"""(.*?)"""', delegated_body, re.S)
            delegated_doc = doc.group(1) if doc else ""
        declines_in_text = (
            re.search(r"not\s+(?:yet\s+)?(?:implemented|wired|supported)",
                      delegated_doc, re.I | re.S) is not None
            or re.search(r"not\s+yet\s+ported", body, re.I) is not None
        )
        refuses = ("raise NotImplementedError" in implementation
                   or ("return None" in implementation and declines_in_text))
        if not refuses:
            continue
        assert training_feature_unsupported_reason(arch, "training_samples"), (
            f"arch/{arch}.py cannot sample but training_samples is not declared "
            f"unsupported for it")


def test_method_scope_narrows_rather_than_hides():
    """A scoped entry answers only for the methods it names."""
    assert training_feature_unsupported_reason("zimage", "text_encoder_training", "lora")
    assert training_feature_unsupported_reason("zimage", "text_encoder_training",
                                               "full_finetune") is None
    # Unknown arch / unknown feature: supported, never a silent hide.
    assert training_feature_unsupported_reason("brand_new_arch", "block_swap") is None
    assert training_feature_unsupported_reason(None, "block_swap") is None
    assert training_feature_unsupported_reason("sensenova", "no_such_feature") is None
    assert training_feature_unsupported_reason("sensenova", "block_swap", "lora") is None
    assert training_feature_unsupported_reason(
        "sensenova", "fused_optimizer_groups", "lora"
    ) is None
    assert training_feature_unsupported_reason(
        "sensenova", "fused_optimizer_groups", "full_finetune"
    )


def test_route_serves_the_new_capability_keys():
    source = (BACKEND / "api" / "schema_routes.py").read_text(encoding="utf-8")
    for key in ("training_feature_unsupported", "training_feature_params",
                "training_feature_labels", "training_sample_supported_params",
                "training_sample_notes", "training_sample_choices", "arch_display_names"):
        assert f'"{key}"' in source, f"GET /schema/arch-capabilities does not serve {key}"


def test_openapi_declares_the_new_capability_keys():
    spec = (REPO / "openapi.yaml").read_text(encoding="utf-8")
    for key in ("training_feature_unsupported", "training_feature_params",
                "training_feature_labels", "training_sample_supported_params",
                "training_sample_notes", "training_sample_choices", "arch_display_names"):
        assert re.search(rf"^        {key}:$", spec, re.M), f"ArchCapabilities lacks {key}"


def test_training_form_is_data_driven():
    """The form must not carry per-architecture booleans for the filter, and its
    capability gates must read the backend table."""
    tsx = TRAINING_CONFIG_TSX.read_text(encoding="utf-8")
    for stale in ("showSD15", "showSDXL", "showZImage", "showFlux2", "showAnima"):
        assert stale not in tsx, f"{stale} is a per-arch filter flag; derive the list instead"
    assert "trainingFeatureUnsupportedReason(" in tsx
    assert "trainingSampleParameterSupported(" in tsx
    assert "trainingSampleNote(" in tsx
    assert "archDisplayName(" in tsx
    for gate in ("blockSwapUnsupported", "fusedGroupsUnsupported",
                 "referenceImagesUnsupported", "textEncoderTrainingUnsupported",
                 "trainingSamplesUnsupported", "vaeUnsupported"):
        assert gate in tsx, f"{gate} gate missing from the training form"


def test_ltx2_native_tread_consumer_is_not_shadowed_by_an_older_refusal():
    for method in ("lora", "full_finetune"):
        assert training_feature_unsupported_reason("ltx2", "token_routing", method) is None
    # Native routing does not imply support for a rewired topology or dropout.
    assert training_feature_unsupported_reason("ltx2", "stochastic_depth", "lora")
    from core.training.ops import ltx2_ops
    from core.models.ltx2_block_loop_wrapper import Ltx2BlockLoopWrapper
    assert callable(ltx2_ops.setup_wrapper)
    assert callable(Ltx2BlockLoopWrapper.attach_tread)


def test_feature_label_literals_do_not_silently_override_each_other():
    import ast
    tree = ast.parse((BACKEND / "api/arch_capabilities.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.AnnAssign)
                and isinstance(n.target, ast.Name) and n.target.id == "TRAINING_FEATURE_LABELS")
    keys = [ast.literal_eval(key) for key in node.value.keys]
    assert len(keys) == len(set(keys))
