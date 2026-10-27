"""A sample control is written only where the architecture reads it.

`TRAINING_SAMPLE_SUPPORTED_PARAMS` already decided which preview controls each
architecture honors, and the frontend already hides the rest. The config
generator and the sample PNG's metadata did not consult it: a SenseNova run
carried `sampler: euler` / `schedule_type: sgm_uniform` in its YAML and stamped
them into every preview PNG, which is not a harmless leftover but a false
statement about how that image was produced -- SenseNova's sample path has no
sampler and no schedule at all, only `timestep_shift`.

Nothing here loads a checkpoint or a database.

Run with:
    venv/Scripts/python.exe -m pytest backend/tests/training_sample_arch_gate_test.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
for _p in (BACKEND, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from source_scan import frontend_definition  # noqa: E402
from api.arch_capabilities import (  # noqa: E402
    TRAINING_SAMPLE_KEY_PARAM, TRAINING_SAMPLE_SUPPORTED_PARAMS,
    training_sample_key_supported,
)
from core.training.base_trainer import BaseTrainer  # noqa: E402
from core.training.training_config import (  # noqa: E402
    _build_sample_section, _GATED_SAMPLE_KEYS_LEADING,
    _GATED_SAMPLE_KEYS_TRAILING,
)

_SD_ONLY = ("sampler", "schedule_type", "nag_enable")
_CFG_CURVE = ("cfg_schedule_type", "cfg_schedule_min", "cfg_schedule_max", "cfg_schedule_power")
_SENSENOVA_ONLY = ("sensenova_timestep_shift", "sensenova_img_cfg_scale",
                   "sensenova_cfg_norm")
_UNGATED = ("sample_every", "width", "height", "prompts", "neg", "seed",
            "guidance_scale", "sample_steps", "image_format")



def test_the_allowlist_names_the_fields_the_arch_handlers_actually_read():
    """Trace handler keywords and native whole-context delegates against the table."""
    arch_dir = BACKEND / "core" / "training" / "arch"
    for key, param in TRAINING_SAMPLE_KEY_PARAM.items():
        ctx_field = key if key.startswith("sensenova_") else key
        readers = {
            f.stem for f in arch_dir.glob("*.py")
            if f.stem not in ("__init__", "base_arch")
            and f"={'sample_ctx.'}{ctx_field}" in f.read_text(encoding="utf-8")
        }
        delegates = {
            "iris_3b": (BACKEND / "core/training/ops/iris_3b_ops.py",
                        BACKEND / "core/models/iris_3b/guidance.py",
                        BACKEND / "core/models/iris_3b/nag.py"),
            "moss_image": (BACKEND / "core/models/moss_image/training_sampling.py",
                           BACKEND / "core/models/moss_image/nag.py"),
            "ideogram4": (BACKEND / "core/training/ops/ideogram4_ops.py",),
        }
        for arch, files in delegates.items():
            handler = (arch_dir / (arch+".py")).read_text(encoding="utf-8")
            source = "\n".join(file.read_text(encoding="utf-8") for file in files)
            assert "trainer,sample_ctx" in handler.replace(" ", "")
            variable = "ctx" if arch in ("moss_image", "iris_3b") else "sample_ctx"
            if (arch in ("moss_image", "iris_3b") and f"ctx.{ctx_field}" in source) or (
                    f"getattr({variable}," in source and any(quote+ctx_field+quote in source for quote in ("'", chr(34)))):
                readers.add(arch)
        declared = {a for a, params in TRAINING_SAMPLE_SUPPORTED_PARAMS.items()
                    if param in params}
        assert readers == declared, (key, sorted(readers), sorted(declared))



@pytest.mark.parametrize("key", _UNGATED + ("prompt", "steps", "cfg_scale"))
def test_an_ungated_key_is_supported_everywhere(key):
    for arch in ("sensenova", "sdxl", "flux2", "unknown", None):
        assert training_sample_key_supported(arch, key)


def test_sensenova_reads_shared_cfg_and_its_own_controls_without_sd_solvers():
    for key in _SD_ONLY:
        assert not training_sample_key_supported("sensenova", key)
    for key in _SENSENOVA_ONLY + _CFG_CURVE:
        assert training_sample_key_supported("sensenova", key)


def test_sdxl_reads_the_sd_controls_and_none_of_sensenovas():
    for key in _SD_ONLY:
        assert training_sample_key_supported("sdxl", key)
    for key in _SENSENOVA_ONLY:
        assert not training_sample_key_supported("sdxl", key)


def test_an_undeclared_architecture_is_not_stripped():
    """_detect_arch answers "unknown" for a model it cannot identify. Absence
    from the table means "not described here", never "supports nothing" --
    stripping an unidentified model's controls would be a silent downgrade."""
    for key in _SD_ONLY + _SENSENOVA_ONLY:
        assert training_sample_key_supported("unknown", key)
        assert training_sample_key_supported(None, key)



def _section(arch):
    return _build_sample_section({}, [{"positive": "p", "negative": ""}], arch)


def test_the_sensenova_section_drops_the_controls_it_cannot_honor():
    section = _section("sensenova")
    for key in _SD_ONLY:
        assert key not in section
    for key in _SENSENOVA_ONLY:
        assert key in section
    for key in _UNGATED:
        assert key in section


def test_the_sdxl_section_is_unchanged_apart_from_the_sensenova_keys():
    section = _section("sdxl")
    for key in _SD_ONLY:
        assert key in section
    for key in _SENSENOVA_ONLY:
        assert key not in section


def test_the_supporting_architecture_keeps_the_original_key_order():
    """A regenerated config for an architecture that reads everything must not
    reshuffle its own section."""
    section = _section("unknown")
    expected = list(_GATED_SAMPLE_KEYS_LEADING) + list(_UNGATED) \
        + list(_GATED_SAMPLE_KEYS_TRAILING)
    assert list(section.keys()) == expected


def test_flux2_section_keeps_shared_cfg_without_sd_solvers():
    section=_section("flux2")
    assert list(section)==list(_CFG_CURVE)+list(_UNGATED)
    assert not any(key in section for key in _SD_ONLY)


def test_the_three_generators_all_go_through_the_gate():
    source = (BACKEND / "core" / "training"
              / "training_config.py").read_text(encoding="utf-8")
    assert source.count('"sample": _build_sample_section(') == 3


# ---------------------------------------------------------------------------
# The sample PNG's metadata
# ---------------------------------------------------------------------------

class _StubArch:
    def __init__(self, name):
        self.name = name


class _StubTrainer:
    _save_sample_with_metadata = BaseTrainer._save_sample_with_metadata

    def __init__(self, arch_name):
        self.arch = _StubArch(arch_name)


def _write_sample(tmp_path, arch_name):
    trainer = _StubTrainer(arch_name)
    path = tmp_path / "s.png"
    trainer._save_sample_with_metadata(
        Image.new("RGB", (8, 8)), path,
        prompt="p", negative_prompt="", steps=50, cfg_scale=4.0, seed=1234,
        width=1024, height=1024,
        sampler="euler", schedule_type="sgm_uniform",
        cfg_schedule_type="constant", cfg_schedule_min=1.0,
        cfg_schedule_max=None, cfg_schedule_power=1.0,
        cfg_rescale_snr_alpha=0.0,
        dynamic_threshold_percentile=0.0, dynamic_threshold_mimic_scale=7.0,
        nag_enable=False, nag_scale=1.0, nag_tau=1.0, nag_alpha=1.0,
        nag_sigma_end=3.0, nag_negative_prompt="",
        sensenova_timestep_shift=3.0, sensenova_img_cfg_scale=1.0,
        sensenova_cfg_norm="global",
    )
    with Image.open(path) as im:
        return dict(im.info)


def test_a_sensenova_preview_does_not_claim_a_sampler(tmp_path):
    info = _write_sample(tmp_path, "sensenova")
    for key in _SD_ONLY:
        assert key not in info, key
    assert info["sensenova_timestep_shift"] == "3.0"
    assert info["sensenova_cfg_norm"] == "global"
    assert info["cfg_schedule_type"] == "constant"


def test_a_sensenova_preview_keeps_what_actually_produced_it(tmp_path):
    info = _write_sample(tmp_path, "sensenova")
    assert info["prompt"] == "p"
    assert info["steps"] == "50"
    assert info["cfg_scale"] == "4.0"
    assert info["seed"] == "1234"
    assert info["width"] == "1024" and info["height"] == "1024"
    assert info["negative_prompt"] == ""


def test_an_sdxl_preview_keeps_the_sd_controls(tmp_path):
    info = _write_sample(tmp_path, "sdxl")
    assert info["sampler"] == "euler"
    assert info["schedule_type"] == "sgm_uniform"
    for key in _SENSENOVA_ONLY:
        assert key not in info


def test_an_unidentified_architecture_still_records_everything(tmp_path):
    info = _write_sample(tmp_path, None)
    for key in _SD_ONLY + _SENSENOVA_ONLY:
        assert key in info


def test_the_yaml_and_the_metadata_cannot_disagree_about_a_control(tmp_path):
    """Same predicate on both sides: a control is either written in the config
    and recorded in the PNG, or in neither."""
    for arch in ("sensenova", "sdxl", "flux2"):
        section = _section(arch)
        info = _write_sample(tmp_path, arch)
        for key in TRAINING_SAMPLE_KEY_PARAM:
            assert (key in section) == (key in info), (arch, key)


def test_the_generated_yaml_round_trips(tmp_path):
    """The section is dumped into the run's config file; a dropped key must not
    leave the document malformed."""
    text = yaml.dump({"sample": _section("sensenova")}, sort_keys=False,
                     allow_unicode=True)
    assert yaml.safe_load(text)["sample"] == _section("sensenova")


# ---------------------------------------------------------------------------
# The frontend gate, which has to fail in the SAME direction
# ---------------------------------------------------------------------------
# There is no JS test runner here, so these read the source. They exist because
# the frontend gate shipped failing CLOSED: an unloaded capability matrix or an
# unrecognised model hid every sample control, including the sampler and
# schedule selects that were unconditional before the gate existed. The comment
# on the helper directly above it in the same file already stated the opposite
# policy.

_PANEL_TS = (BACKEND.parent / "frontend" / "src" / "components" / "training"
             / "TrainingConfig.tsx").read_text(encoding="utf-8")


def _helper_body():
    """The gate's definition, wherever it lives.

    It has already moved once (api.ts -> trainingCapabilities.ts, which
    re-exports through api.ts), so it is looked up by symbol.
    """
    return frontend_definition("trainingSampleParameterSupported")


def test_the_frontend_gate_fails_open_on_an_unloaded_matrix():
    body = _helper_body()
    assert "return true" in body, body
    # The shipped form. `if (!arch) return false` hides everything the moment
    # the model list has not resolved the architecture yet.
    assert "return false" not in body, body


def test_the_frontend_gate_only_hides_for_a_declared_architecture():
    body = _helper_body()
    assert "!table" in body and "!table[arch]" in body


def test_the_sensenova_preview_controls_sit_inside_the_sample_section():
    """They were eleven cards away, among the memory options -- which is where
    they were looked for and not found."""
    sample_card = _PANEL_TS.index("Sample Generation (Optional)")
    controls = _PANEL_TS.index("Flow Preview Options")
    next_card = _PANEL_TS.index("Debug Options", sample_card)
    assert sample_card < controls < next_card
    assert "SenseNova Sample Generation" not in _PANEL_TS


def test_edit_mode_backfills_preview_defaults_but_not_the_explicit_only_keys():
    """A control the run's YAML predates renders blank otherwise, while the
    backend is really applying its default. cfg_uncond_drop_rate must stay out
    of it: there, absent and 0.0 mean different things."""
    start = _PANEL_TS.index("if (!editRunId || !trainingDefaults) return;")
    block = _PANEL_TS[start:_PANEL_TS.index("}, [trainingDefaults, editRunId]);", start)]
    assert 'key.startsWith("sample_")' in block
    assert 'key.startsWith("sensenova_sample_")' in block
    assert 'key.startsWith("anima_sample_")' in block
    assert "existing.get(key) === undefined" in block, "must not overwrite the run's own value"
    assert "cfg_uncond_drop_rate" not in block
