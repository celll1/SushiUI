"""BF16 DoRA on fixed native Qwen-only graphs."""
import pytest
from moss_image_native_qwen_structure_test import probe


@pytest.mark.parametrize('profile',['residual','gated','hybrid','gated_hybrid'])
def test_bf16_qwen_dora_with_frozen_native_structure(tmp_path,profile):
    probe(tmp_path,profile,'lora',True,dtype='bf16')
