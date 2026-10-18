"""FP8 base execution through the production sampler and generation receipt."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import fp8_base as fp8
from core.models.moss_image.runtime import sample_latents
from moss_image_fp8_base_test import trainer_and_source
from moss_image_runtime_test import arguments


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_fp8_sampler_and_receipt_restore_with_adapter_release(kind):
    trainer,model=trainer_and_source(kind)
    positive=torch.ones(1,5,16);negative=torch.zeros(1,3,16)
    native=sample_latents(**arguments(model,positive,negative))
    expected=sample_latents(**arguments(trainer.transformer,positive,negative))
    file=SimpleNamespace(metadata=fp8.metadata(trainer),name='sampler',branch_name='sampler',step_range=None)
    session=SimpleNamespace(file_active=lambda file:True)
    prepared=fp8.prepare_generation([file],model)
    restore=fp8.install_generation(session,[file],model,prepared)
    receipt={}
    actual=sample_latents(**arguments(model,positive,negative),receipt=receipt)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    entry=receipt['fp8_base']['adapters'][0]
    assert entry['dtype']==kind and entry['function_sha256']==trainer._moss_fp8_record['function_sha256']
    assert entry['artifact']=='sampler'
    restore()
    restored=sample_latents(**arguments(model,positive,negative),receipt=receipt)
    torch.testing.assert_close(restored,native,rtol=0,atol=0)
    assert 'fp8_base' not in receipt
    assert not torch.cuda.is_initialized()
