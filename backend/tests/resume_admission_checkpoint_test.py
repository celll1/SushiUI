"""Resume admission errors must preserve the complete selected checkpoint."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.training import base_trainer as module
from core.training.base_trainer import BaseTrainer


def _run_handler(trainer, error):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    train = next(node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == "train")
    protected = next(node for node in ast.walk(train) if isinstance(node, ast.Try)
        and any(isinstance(handler.type, ast.Name) and handler.type.id == "KeyboardInterrupt"
                for handler in node.handlers))
    function = ast.parse("def exercise(self, error):\n    global_step = 40\n    epoch = 0\n    try:\n        raise error\n    except Exception:\n        pass\n").body[0]
    function.body[-1].handlers = deepcopy(protected.handlers)
    scope = dict(vars(module))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "<resume-save-handler>", "exec"), scope)
    scope["exercise"](trainer, error)


@pytest.mark.parametrize("error", [ValueError("epoch/source/history differs"), KeyboardInterrupt()])
def test_actual_handlers_do_not_overwrite_resume_bundle_before_backward(tmp_path, error):
    originals = {tmp_path/name: name.encode() for name in
        ("run_step_000040.safetensors", "run_step_000040_optimizer.pt", "run_step_000040_state.json")}
    for path, content in originals.items():
        path.write_bytes(content)
    closed = []
    trainer = SimpleNamespace(log_prefix="[test]", _backwards_completed=0,
        _resume_checkpoint_label=str(next(iter(originals))),
        writer=SimpleNamespace(close=lambda: closed.append(True)),
        _refuse_save_before_ming_runtime_restore=lambda: False,
        _refuse_save_after_partial_step=lambda *args: False)
    trainer._preserve_untrained_resume_checkpoint = lambda: BaseTrainer._preserve_untrained_resume_checkpoint(trainer)
    with pytest.raises(type(error)) as raised:
        _run_handler(trainer, error)
    assert raised.value is error
    assert closed == [True]
    assert {p:p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.parametrize("source,backwards,expected", [
    ("saved.safetensors", 0, True), (Path("saved.safetensors"), 0, True),
    (None, 0, False), ("latest", 0, False), ("saved.safetensors", 1, False),
    ("saved.safetensors", None, False),
])
def test_only_a_loaded_resume_without_completed_backward_is_preserved(source, backwards, expected):
    trainer = SimpleNamespace(log_prefix="[test]", _resume_checkpoint_label=source,
                              _backwards_completed=backwards)
    assert BaseTrainer._preserve_untrained_resume_checkpoint(trainer) is expected
