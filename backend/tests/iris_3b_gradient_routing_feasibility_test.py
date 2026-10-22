"""Reference-batch decoder freezing must retain Vision and RGB gradients."""
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_reference_artifacts_test import fixture
from iris_3b_reference_encoder_test import references
from core.models.iris_3b.runtime import training_loss


from core.models.iris_3b.training_references import route_decoder_gradients
from core.training.ops.iris_3b_ops import encode_prompts


@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('mixed',[False,True])
def test_decoder_routing_preserves_vision_and_dit_flow(tmp_path,checkpoint,mixed):
    model,cfg,encoder=fixture(tmp_path)
    model.requires_grad_(True).train()
    encoder.decoder.requires_grad_(True).train()
    encoder.vision.requires_grad_(True).train()
    if checkpoint:
        for module in (encoder.decoder,encoder.vision):
            module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    prompts=['red fox','blue dog'] if mixed else ['red fox']
    rows=[references(),[]] if mixed else [references()]
    baseline=encoder.encode_training(prompts,rows)
    trainer=SimpleNamespace(iris_3b_encoder=encoder,transformer=model,config={'gradient_routing_ve':True})
    paths=[]
    for row_index,row in enumerate(rows):
        saved=[]
        for index,image in enumerate(row):
            path=tmp_path/f'ref_{row_index}_{index}.png';image.save(path);saved.append(str(path))
        paths.append(saved)
    encoded=encode_prompts(trainer,prompts,reference_image_paths=paths,requires_grad=True)
    from core.models.iris_3b.vendor.text.base import TextEncoding
    routed=TextEncoding(torch.cat([value[0] for value in encoded]),torch.stack([value[1] for value in encoded]))
    torch.testing.assert_close(routed.embeddings,baseline.embeddings,rtol=0,atol=0)
    assert all(p.requires_grad for p in encoder.decoder.parameters())
    assert encoder.decoder.is_gradient_checkpointing is checkpoint
    size=len(prompts)
    result=training_loss(model,cfg,torch.zeros(size,3,8,12),routed.embeddings,routed.mask,
                        noise=torch.ones(size,3,8,12),timestep_idx=torch.full((size,),500)).loss
    result.backward()
    assert all(p.grad is None for p in encoder.decoder.parameters())
    for module in (encoder.vision,model):
        assert any(p.grad is not None and bool(p.grad.abs().any()) for p in module.parameters())
    encoder.decoder.zero_grad(set_to_none=True)
    # A reference-free batch resumes normal decoder learning.
    encoded=encode_prompts(trainer,['red fox'],requires_grad=True)
    plain=TextEncoding(encoded[0][0],encoded[0][1].unsqueeze(0))
    training_loss(model,cfg,torch.zeros(1,3,8,12),plain.embeddings,plain.mask,
                  noise=torch.ones(1,3,8,12),timestep_idx=torch.tensor([500])).loss.backward()
    assert any(p.grad is not None and bool(p.grad.abs().any()) for p in encoder.decoder.parameters())
    for row in rows:
        for image in row:image.close()
    assert not torch.cuda.is_initialized()


def test_routing_restores_parameters_checkpoint_flags_and_pending_grads_on_error(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    encoder.decoder.requires_grad_(True).train()
    encoder.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    parameter=next(encoder.decoder.parameters())
    parameter.grad=torch.ones_like(parameter)
    before=parameter.grad.clone()
    trainer=SimpleNamespace(iris_3b_encoder=encoder)
    with pytest.raises(RuntimeError,match='cancelled'):
        with route_decoder_gradients(trainer,True):
            assert not parameter.requires_grad and not encoder.decoder.is_gradient_checkpointing
            raise RuntimeError('cancelled')
    assert all(p.requires_grad for p in encoder.decoder.parameters())
    assert encoder.decoder.is_gradient_checkpointing
    torch.testing.assert_close(parameter.grad,before,rtol=0,atol=0)


def test_all_cfg_null_references_retain_decoder_gradients(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    encoder.decoder.requires_grad_(True).train()
    trainer=SimpleNamespace(iris_3b_encoder=encoder,transformer=model,config={'gradient_routing_ve':True})
    rows=encode_prompts(trainer,['red fox'],requires_grad=True,
                       reference_image_paths=[['does-not-exist.png']],cfg_null=[True])
    training_loss(model,cfg,torch.zeros(1,3,8,12),rows[0][0],rows[0][1].unsqueeze(0),
                  noise=torch.ones(1,3,8,12),timestep_idx=torch.tensor([500])).loss.backward()
    assert any(p.grad is not None and bool(p.grad.abs().any()) for p in encoder.decoder.parameters())


def test_decoder_only_reference_routing_explains_missing_gradient_path(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    encoder.decoder.requires_grad_(True).train()
    trainer=SimpleNamespace(iris_3b_encoder=encoder,transformer=model,config={'gradient_routing_ve':True})
    image=references()[0];path=tmp_path/'ref.png';image.save(path);image.close()
    with pytest.raises(ValueError,match='decoder-only training'):
        encode_prompts(trainer,['red fox'],requires_grad=True,reference_image_paths=[[str(path)]])
    assert all(p.requires_grad for p in encoder.decoder.parameters())


def test_routed_backward_preserves_previously_accumulated_decoder_gradients(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    encoder.decoder.requires_grad_(True).train()
    encoder.vision.requires_grad_(True).train()
    encoder.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    trainer=SimpleNamespace(iris_3b_encoder=encoder,transformer=model,config={'gradient_routing_ve':True})
    def backward(paths=None):
        rows=encode_prompts(trainer,['red fox'],requires_grad=True,reference_image_paths=paths)
        training_loss(model,cfg,torch.zeros(1,3,8,12),rows[0][0],rows[0][1].unsqueeze(0),
                      noise=torch.ones(1,3,8,12),timestep_idx=torch.tensor([500])).loss.backward()
    backward()
    pending={name:p.grad.clone() for name,p in encoder.decoder.named_parameters() if p.grad is not None}
    image=references()[0];path=tmp_path/'ref.png';image.save(path);image.close()
    backward([[str(path)]])
    assert pending
    for name,p in encoder.decoder.named_parameters():
        if name in pending:torch.testing.assert_close(p.grad,pending[name],rtol=0,atol=0)
        else:assert p.grad is None
