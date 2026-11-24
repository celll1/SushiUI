from core.training.latent_snapshot_retention import keep_step, thin


def test_thinning_keeps_recent_then_sparser_history(tmp_path):
    for step in range(0, 100001, 100):
        (tmp_path / f"step_{step:06d}").mkdir()
    (tmp_path / "notes").mkdir()
    thin(tmp_path, 100000, 5000)
    kept = sorted(int(p.name[5:]) for p in tmp_path.iterdir() if p.name.startswith("step_"))
    assert [s for s in kept if s >= 95000] == list(range(95000, 100001, 100))
    assert [s for s in kept if 50000 <= s < 95000] == list(range(50000, 95000, 1000))
    assert [s for s in kept if s < 50000] == list(range(0, 50000, 10000))
    assert (tmp_path / "notes").exists()


def test_zero_keeps_everything(tmp_path):
    (tmp_path / "step_000100").mkdir()
    assert thin(tmp_path, 100000, 0) == 0 and (tmp_path / "step_000100").exists()
    assert keep_step(0, 0, 5000)
