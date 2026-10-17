"""Equipped parent IO remains frozen through cumulative merges and exact resume."""
import pytest
import torch


def test_parent_relora_cumulative_export(tmp_path):
    from moss_image_training_public_test import test_relora_shared_dataset_loop_exports_merged_updates
    test_relora_shared_dataset_loop_exports_merged_updates(tmp_path,parent=True)


@pytest.mark.parametrize('rejection',[None,'missing','wrong_base','wrong_parent_io','wrong_rank','wrong_artifact','wrong_state','zero_state','wrong_recipe'])
def test_parent_relora_postmerge_continuation(tmp_path,monkeypatch,rejection):
    from moss_image_training_public_test import test_relora_postmerge_continuation
    test_relora_postmerge_continuation(tmp_path,monkeypatch,rejection,parent=True)


def test_parent_relora_public_http_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',unet=True,parent=True)
