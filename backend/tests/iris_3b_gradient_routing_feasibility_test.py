"""Reference-batch decoder freezing must retain Vision and RGB gradients."""
from contextlib import contextmanager
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_reference_artifacts_test import fixture
from iris_3b_reference_encoder_test import references
from core.models.iris_3b.runtime import training_loss


@contextmanager
def frozen_decoder_forward(decoder):
    parameters=[(parameter,parameter.requires_grad) for parameter in decoder.parameters()]
    checkpoint_flags=[(module,module.gradient_checkpointing) for module in decoder.modules()
                      if hasattr(module,'gradient_checkpointing')]
    try:
        decoder.requires_grad_(False)
        # Recompute would see restored trainable parameters after this context exits.
        for module,_ in checkpoint_flags:module.gradient_checkpointing=False
        yield
    finally:
        for parameter,flag in parameters:parameter.requires_grad_(flag)
        for module,flag in checkpoint_flags:module.gradient_checkpointing=flag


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
    with frozen_decoder_forward(encoder.decoder):
        routed=encoder.encode_training(prompts,rows)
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
    plain=encoder.encode_training(['red fox'])
    training_loss(model,cfg,torch.zeros(1,3,8,12),plain.embeddings,plain.mask,
                  noise=torch.ones(1,3,8,12),timestep_idx=torch.tensor([500])).loss.backward()
    assert any(p.grad is not None and bool(p.grad.abs().any()) for p in encoder.decoder.parameters())
    for row in rows:
        for image in row:image.close()
    assert not torch.cuda.is_initialized()
