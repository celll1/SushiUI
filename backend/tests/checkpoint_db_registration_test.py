"""``TrainingCheckpoint`` DB registration on periodic saves.

Run 121 (SenseNova full fine-tune) has real checkpoint files on disk but zero
rows in ``training_checkpoints``. The Training Monitor's checkpoint list
(``GET /training/runs/{id}/checkpoints``) reads the DB table exclusively --
it does not fall back to scanning the filesystem -- so those checkpoints are
invisible in the UI despite existing on disk.

Root cause: DB registration for this table was implemented once, in the
pre-refactor ``lora_trainer.py`` (commit 6b128594), and lost when the
architecture refactor rebuilt checkpoint saving around
``BaseTrainer._save_checkpoint_bundle``. Only ``vae_trainer.py`` (a separate,
non-``BaseTrainer`` code path) still writes this table.

This test exercises the fix -- ``BaseTrainer._record_checkpoint_db_row`` /
``_delete_checkpoint_db_row``, wired into ``_save_checkpoint_bundle`` and
``_cleanup_old_checkpoints`` -- against every checkpoint LAYOUT actually used
by a trainer in this repo: a single safetensors file, a sharded
index+shards save, and a ControlNet "standard" directory save. All with an
isolated in-memory training DB; the real ``training.db`` is never touched.

Run with:
    venv/Scripts/python.exe -m pytest backend/tests/checkpoint_db_registration_test.py -q
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import core.training.base_trainer as bt  # noqa: E402
import core.training.controlnet_trainer as ct  # noqa: E402
import database as db_module  # noqa: E402
from database.models import (  # noqa: E402
    TrainingBase,
    TrainingCheckpoint,
    TrainingMetrics,
    TrainingRun,
)
from database.training_detail_store import (  # noqa: E402
    RUN_DB_V2,
    initialize_run_detail_database,
    open_run_detail_session,
)
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402


class FakeTrainer:
    """The shipped checkpoint-bundle methods, with only the writers faked."""

    _safe_unlink = bt.BaseTrainer._safe_unlink
    _begin_checkpoint_bundle = bt.BaseTrainer._begin_checkpoint_bundle
    _note_checkpoint_bundle_stage = bt.BaseTrainer._note_checkpoint_bundle_stage
    _completed_checkpoint_bundle_stages = bt.BaseTrainer._completed_checkpoint_bundle_stages
    _record_checkpoint_db_row = bt.BaseTrainer._record_checkpoint_db_row
    _delete_checkpoint_db_row = bt.BaseTrainer._delete_checkpoint_db_row
    _cleanup_old_checkpoints = bt.BaseTrainer._cleanup_old_checkpoints

    def __init__(self, output_dir: Path, run_id=1, layout: str = "single_file"):
        self.output_dir = Path(output_dir)
        self.run_name = "run121"
        self.log_prefix = "[Test]"
        self.run_id = run_id
        self.layout = layout
        self.events = []

    def save_checkpoint(self, step: int, epoch: int) -> None:
        self.events.append(("save", step))
        base = f"{self.run_name}_step_{step:06d}"
        if self.layout == "single_file":
            (self.output_dir / f"{base}.safetensors").write_bytes(b"w" * 16)
        elif self.layout == "sharded":
            index = self.output_dir / f"{base}.safetensors.index.json"
            shard1 = f"{base}-00001-of-00002.safetensors"
            shard2 = f"{base}-00002-of-00002.safetensors"
            (self.output_dir / shard1).write_bytes(b"a" * 10)
            (self.output_dir / shard2).write_bytes(b"b" * 6)
            index.write_text(
                '{"weight_map": {"w1": "%s", "w2": "%s"}}' % (shard1, shard2)
            )
        elif self.layout == "controlnet_dir":
            ckpt_dir = self.output_dir / f"{self.run_name}_controlnet_step_{step:06d}"
            ckpt_dir.mkdir()
            (ckpt_dir / "config.json").write_text("{}")
            (ckpt_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"x" * 20)
        else:
            raise AssertionError(f"unknown layout {self.layout}")


class ControlNetFakeTrainer(FakeTrainer):
    """Exercises ControlNetTrainer's own ``_cleanup_old_checkpoints`` override."""

    _cleanup_old_checkpoints = ct.ControlNetTrainer._cleanup_old_checkpoints

    def __init__(self, output_dir: Path, run_id=1):
        super().__init__(output_dir, run_id=run_id, layout="controlnet_dir")
        self.controlnet_type = "standard"


class TrainingDbCase(unittest.TestCase):
    """Isolated in-memory training DB -- the real training.db is never opened."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        TrainingBase.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        session = self.SessionLocal()
        session.add(TrainingRun(
            id=1,
            run_id="checkpoint-test",
            run_name="run121",
            training_method="lora",
            base_model_path="model",
            output_dir=str(self.dir),
            total_steps=1000,
        ))
        session.commit()
        session.close()

        original = db_module.get_training_db

        def fake_get_training_db():
            session = self.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        db_module.get_training_db = fake_get_training_db
        self.addCleanup(lambda: setattr(db_module, "get_training_db", original))

    def all_checkpoints(self):
        session = self.SessionLocal()
        try:
            return session.query(TrainingCheckpoint).order_by(TrainingCheckpoint.step).all()
        finally:
            session.close()


# ---------------------------------------------------------------------------
# 1. Registration across every on-disk layout a trainer actually writes
# ---------------------------------------------------------------------------

class InterruptedCatalogTest(TrainingDbCase):
    def test_complete_emergency_registers_each_layout_without_pruning(self):
        for index,layout in enumerate(('single_file','sharded','controlnet_dir')):
            directory=self.dir/layout;directory.mkdir()
            trainer=FakeTrainer(directory,layout=layout)
            old,new=index*30+10,index*30+20
            trainer.save_checkpoint(old,0)
            trainer._record_checkpoint_db_row(old,0,set())
            trainer.save_checkpoint(new,1)
            before=set(directory.iterdir())
            self.assertTrue(bt.BaseTrainer._cleanup_complete_interrupted_save(
                trainer,True,True,True,1,1,new,emergency=True,epoch=1))
            self.assertEqual(set(directory.iterdir()),before)
            rows={row.step:row for row in self.all_checkpoints()}
            self.assertIn(old,rows)
            self.assertEqual(rows[new].epoch,1)
            self.assertTrue(Path(rows[new].file_path).exists())

    def test_failed_primary_deletion_keeps_catalog_and_companions(self):
        trainer=FakeTrainer(self.dir)
        for step in (10,20):
            trainer.save_checkpoint(step,0)
            trainer._record_checkpoint_db_row(step,0,set())
        old=self.dir/'run121_step_000010.safetensors'
        optimizer=self.dir/'run121_step_000010_optimizer.pt';optimizer.write_bytes(b'o')
        state=self.dir/'run121_step_000010_state.json';state.write_text('{}')
        original=trainer._safe_unlink
        trainer._safe_unlink=lambda path:False if path==old else original(path)
        trainer._cleanup_old_checkpoints(1)
        bt.BaseTrainer._cleanup_old_optimizer_states(trainer,1,current_step=20)
        self.assertEqual([row.step for row in self.all_checkpoints()],[10,20])
        self.assertTrue(old.exists() and optimizer.exists() and state.exists())
        trainer._safe_unlink=original
        trainer._cleanup_old_checkpoints(1)
        self.assertEqual([row.step for row in self.all_checkpoints()],[20])

    def test_controlnet_failed_directory_deletion_keeps_catalog_and_sidecars(self):
        trainer=ControlNetFakeTrainer(self.dir)
        for step in (10,20):
            trainer.save_checkpoint(step,0)
            trainer._record_checkpoint_db_row(step,0,set())
        optimizer=self.dir/'run121_step_000010_optimizer.pt';optimizer.write_bytes(b'o')
        state=self.dir/'run121_step_000010_state.json';state.write_text('{}')
        with patch.object(bt.BaseTrainer,'_safe_remove_checkpoint_entry',return_value=False):
            trainer._cleanup_old_checkpoints(1)
        bt.BaseTrainer._cleanup_old_optimizer_states(trainer,1,current_step=20)
        self.assertEqual([row.step for row in self.all_checkpoints()],[10,20])
        self.assertTrue((self.dir/'run121_controlnet_step_000010').is_dir())
        self.assertTrue(optimizer.exists() and state.exists())


class RegistrationLayoutTest(TrainingDbCase):
    def test_recovering_interrupted_catalog_skips_quarantine_and_provisional_weights(self):
        trainer=FakeTrainer(self.dir)
        (self.dir/f'run121{bt.QUARANTINE_ENTRY_MARKER}_step_000025.safetensors').write_bytes(b'q')
        (self.dir/'run121_step_000025-part00000.tmp.safetensors').write_bytes(b'p')
        trainer._record_checkpoint_db_row(25,0,set())
        self.assertEqual(self.all_checkpoints(),[])
        trainer.save_checkpoint(25,0)
        trainer._record_checkpoint_db_row(25,0,set())
        rows=self.all_checkpoints()
        self.assertEqual(len(rows),1)
        self.assertEqual(Path(rows[0].file_path).name,'run121_step_000025.safetensors')

    def test_repa_projector_and_control_receipt_do_not_become_primary_checkpoint(self):
        trainer=FakeTrainer(self.dir)
        before=set(self.dir.iterdir())
        trainer.save_checkpoint(step=10,epoch=1)
        (self.dir/'run121_step_000010.repa.safetensors').write_bytes(b'p'*64)
        (self.dir/'run121_step_000010_control_bundle.json').write_text('{}')
        trainer._record_checkpoint_db_row(step=10,epoch=1,before_entries=before)
        rows=self.all_checkpoints()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0].checkpoint_name,'run121_step_000010.safetensors')
        self.assertEqual(rows[0].file_path,str(self.dir/'run121_step_000010.safetensors'))


    def test_relora_companion_does_not_become_primary_checkpoint(self):
        trainer = FakeTrainer(self.dir)
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=10, epoch=1)
        (self.dir / "run121_step_000010_relora_base.safetensors").write_bytes(b"b" * 64)
        (self.dir / "run121_step_000010_relora_bundle.json").write_text("{}")
        trainer._record_checkpoint_db_row(step=10, epoch=1, before_entries=before)
        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].checkpoint_name, "run121_step_000010.safetensors")
        self.assertEqual(rows[0].file_path, str(self.dir / "run121_step_000010.safetensors"))

    def test_single_file_checkpoint_is_registered(self):
        trainer = FakeTrainer(self.dir, layout="single_file")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=100, epoch=2)
        trainer._record_checkpoint_db_row(step=100, epoch=2, before_entries=before)

        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.run_id, 1)
        self.assertEqual(row.step, 100)
        self.assertEqual(row.epoch, 2)
        self.assertEqual(row.checkpoint_name, "run121_step_000100.safetensors")
        self.assertEqual(row.file_size, 16)

    def test_sharded_checkpoint_uses_index_as_entry_and_sums_shard_bytes(self):
        trainer = FakeTrainer(self.dir, layout="sharded")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=200, epoch=0)
        trainer._record_checkpoint_db_row(step=200, epoch=0, before_entries=before)

        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row.checkpoint_name.endswith(".safetensors.index.json"))
        # 10 (shard1) + 6 (shard2) + the index.json's own text bytes.
        index_path = self.dir / "run121_step_000200.safetensors.index.json"
        self.assertEqual(row.file_size, 10 + 6 + index_path.stat().st_size)

    def test_controlnet_standard_directory_checkpoint_is_registered(self):
        trainer = FakeTrainer(self.dir, layout="controlnet_dir")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=300, epoch=1)
        trainer._record_checkpoint_db_row(step=300, epoch=1, before_entries=before)

        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.checkpoint_name, "run121_controlnet_step_000300")
        self.assertEqual(row.file_size, len("{}") + 20)



class RegistrationBehaviorTest(TrainingDbCase):
    def test_v2_rewind_keeps_overlapping_resume_sessions(self):
        session = self.SessionLocal()
        run = session.query(TrainingRun).filter_by(id=1).one()
        run.detail_store = RUN_DB_V2
        run.detail_schema_version = 2
        run.detail_state = "ready"
        run.detail_db_name = "training_run.db"
        session.commit()
        initialize_run_detail_database(run)
        detail = open_run_detail_session(run)
        detail.add_all([
            TrainingMetrics(run_id=run.id, step=step, loss=float(step))
            for step in range(1, 5)
        ])
        detail.commit()
        detail.close()
        session.close()

        detail = open_run_detail_session(run)
        detail.add_all([
            TrainingMetrics(run_id=run.id, resume_seq=1, step=2, loss=20.0),
            TrainingMetrics(run_id=run.id, resume_seq=1, step=3, loss=30.0),
        ])
        detail.commit()
        detail.close()

        session = self.SessionLocal()
        self.assertEqual(session.query(TrainingMetrics).count(), 0)
        run = session.query(TrainingRun).filter_by(id=1).one()
        detail = open_run_detail_session(run)
        rows = (detail.query(TrainingMetrics)
                .order_by(TrainingMetrics.resume_seq, TrainingMetrics.step).all())
        self.assertEqual(
            [(row.resume_seq, row.step, row.loss) for row in rows],
            [(0, 1, 1.0), (0, 2, 2.0), (0, 3, 3.0), (0, 4, 4.0),
             (1, 2, 20.0), (1, 3, 30.0)],
        )
        detail.close()
        session.close()

    def test_v2_checkpoint_is_registered_only_in_run_database(self):
        session = self.SessionLocal()
        run = session.query(TrainingRun).filter_by(id=1).one()
        run.detail_store = RUN_DB_V2
        run.detail_schema_version = 2
        run.detail_state = "ready"
        run.detail_db_name = "training_run.db"
        session.commit()
        initialize_run_detail_database(run)
        session.close()

        trainer = FakeTrainer(self.dir, layout="single_file")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=25, epoch=0)
        trainer._record_checkpoint_db_row(step=25, epoch=0, before_entries=before)

        self.assertEqual(self.all_checkpoints(), [])
        session = self.SessionLocal()
        run = session.query(TrainingRun).filter_by(id=1).one()
        detail = open_run_detail_session(run)
        self.assertEqual(detail.query(TrainingCheckpoint).one().step, 25)
        detail.close()
        session.close()

    def test_resaving_the_same_step_upserts_not_duplicates(self):
        trainer = FakeTrainer(self.dir, layout="single_file")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=50, epoch=0)
        trainer._record_checkpoint_db_row(step=50, epoch=0, before_entries=before)

        # A retry overwrites the same file with different content/size.
        (self.dir / "run121_step_000050.safetensors").write_bytes(b"y" * 40)
        trainer._record_checkpoint_db_row(step=50, epoch=1, before_entries=set())

        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].epoch, 1)
        self.assertEqual(rows[0].file_size, 40)

    def test_run_id_none_is_a_silent_noop(self):
        trainer = FakeTrainer(self.dir, run_id=None, layout="single_file")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=10, epoch=0)
        trainer._record_checkpoint_db_row(step=10, epoch=0, before_entries=before)
        self.assertEqual(self.all_checkpoints(), [])

    def test_no_new_entry_found_is_a_silent_noop(self):
        """A step where save_checkpoint() somehow wrote nothing matching the
        marker (e.g. an unrecognized future layout) must not raise or insert
        a bogus row."""
        trainer = FakeTrainer(self.dir, layout="single_file")
        before = set(self.dir.iterdir())
        # Do NOT call save_checkpoint(): nothing new on disk for step 999.
        trainer._record_checkpoint_db_row(step=999, epoch=0, before_entries=before)
        self.assertEqual(self.all_checkpoints(), [])

    def test_db_failure_during_registration_does_not_raise(self):
        """Training must survive a DB hiccup (locked file, disk full, etc.)."""
        def raising_get_training_db():
            raise RuntimeError("simulated DB failure")
            yield  # pragma: no cover - generator shape only

        db_module.get_training_db = raising_get_training_db

        trainer = FakeTrainer(self.dir, layout="single_file")
        before = set(self.dir.iterdir())
        trainer.save_checkpoint(step=77, epoch=0)
        # Must not raise.
        trainer._record_checkpoint_db_row(step=77, epoch=0, before_entries=before)



class BundleAndPruningTest(TrainingDbCase):
    def test_save_checkpoint_bundle_registers_the_row(self):
        trainer = FakeTrainer(self.dir, layout="single_file")

        def save_training_state(step, epoch, batch_idx, multi_noise_timesteps):
            (self.dir / f"run121_step_{step:06d}_state.json").write_text("{}")

        def save_optimizer_state(step):
            (self.dir / f"run121_step_{step:06d}_optimizer.pt").write_bytes(b"o")

        trainer.save_training_state = save_training_state
        trainer.save_optimizer_state = save_optimizer_state
        trainer.save_ema_state = lambda step: None
        trainer._save_ema_checkpoint = lambda step, epoch: None
        trainer._log_metrics_to_db = lambda step, force_flush=True: None
        trainer._save_checkpoint_bundle = bt.BaseTrainer._save_checkpoint_bundle.__get__(trainer)

        trainer._save_checkpoint_bundle(step=500, epoch=3, batch_idx=0, multi_noise_timesteps=1)

        rows = self.all_checkpoints()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].step, 500)
        self.assertEqual(rows[0].epoch, 3)
        # Sidecars written by later stages must not be folded into the
        # weights-stage entry's registered size.
        self.assertEqual(rows[0].file_size, 16)

    def test_pruning_an_old_checkpoint_deletes_its_db_row(self):
        trainer = FakeTrainer(self.dir, layout="single_file")
        for step in (100, 200, 300):
            before = set(self.dir.iterdir())
            trainer.save_checkpoint(step=step, epoch=0)
            trainer._record_checkpoint_db_row(step=step, epoch=0, before_entries=before)

        self.assertEqual(len(self.all_checkpoints()), 3)

        trainer._cleanup_old_checkpoints(max_step_saves_to_keep=2)

        rows = self.all_checkpoints()
        remaining_steps = {r.step for r in rows}
        self.assertEqual(remaining_steps, {200, 300})

    def test_controlnet_cleanup_override_also_deletes_the_db_row(self):
        trainer = ControlNetFakeTrainer(self.dir)
        for step in (10, 20, 30):
            before = set(self.dir.iterdir())
            trainer.save_checkpoint(step=step, epoch=0)
            trainer._record_checkpoint_db_row(step=step, epoch=0, before_entries=before)

        self.assertEqual(len(self.all_checkpoints()), 3)

        trainer._cleanup_old_checkpoints(max_step_saves_to_keep=1)

        rows = self.all_checkpoints()
        self.assertEqual({r.step for r in rows}, {30})


if __name__ == "__main__":
    unittest.main()
