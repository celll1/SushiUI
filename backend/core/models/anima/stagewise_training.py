"""One shared middle graph and suffix-only CFG surveys for a logical batch."""
import torch


class StagewisePrediction:
    def __init__(self, trainer, noisy, sigma, context, auxiliary, pairing, groups):
        self.batch, self.pairing = len(noisy), pairing
        self.device, self.dtype, self.mixed = noisy.device, trainer.training_dtype, trainer.mixed_precision
        self.indices = {}
        boxes = []
        for index, group in enumerate(groups):
            if len(group.members) != 1 or group.input != group.members[0][1].core:
                raise ValueError('Stagewise training requires independent zero-halo cores')
            self.indices[group.input] = index
            boxes.append(group.input)
        model = getattr(trainer.transformer, 'module', trainer.transformer)
        if torch.distributed.is_initialized():
            raise ValueError('Stagewise handoff requires an audited distributed reducer before multi-rank training')
        from core.training.partition import can_share_partition_inputs
        if pairing is not None and not can_share_partition_inputs(model, trainer.config):
            raise ValueError('Stagewise CFG survey requires deterministic module execution')
        if pairing is not None:
            noisy, sigma = pairing.expand(noisy), pairing.expand(sigma)
            context, auxiliary = pairing.context, pairing.auxiliary
        self.image = trainer.transformer(x=noisy.unsqueeze(2),timesteps=sigma,context=context,
            padding_mask=noisy.new_zeros(len(noisy),1,*noisy.shape[-2:]),
            target_input_ids=auxiliary['t5_input_ids'],target_attention_mask=auxiliary['t5_attn_mask'],
            source_attention_mask=auxiliary['source_mask'],
            stagewise_boxes=boxes,stagewise_handoff=True)

    def prediction(self, group, *, survey=False):
        with torch.autocast(self.device.type,dtype=self.dtype,enabled=self.mixed):
            return self._prediction(group,survey=survey)

    def _prediction(self, group, *, survey=False):
        index = self.indices[group.input]
        if self.pairing is None:
            return self.image.predict(index)
        pairing, batch = self.pairing, self.batch
        rows = None
        if survey:
            rows = torch.cat((pairing.indices,torch.arange(batch,batch+len(pairing.indices),device=pairing.indices.device)))
            pairing, batch = pairing.selected_rows(batch), len(pairing.indices)
        result = self.image.predict(index,rows=rows)
        from core.training.anima_experiments import split_pair_prediction
        return split_pair_prediction(result,pairing,batch)

    def backward_tile(self, index, loss):
        self.image.backward_tile(index,loss)

    def finish_backward(self):
        self.image.finish_backward()
