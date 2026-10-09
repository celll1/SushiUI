"""Full Iris transformer ownership and strict native artifact writing."""

from pathlib import Path

from core.training.adapters.base_adapter import (
    BaseFullParameterAdapter, reject_quantized_base, resolve_component_lr)


class Iris3BFullParameterAdapter(BaseFullParameterAdapter):
    def prepare_models_for_training(self):
        trainer = self.trainer
        if getattr(trainer, "train_text_encoder", False):
            raise ValueError("Iris text-encoder training integration is pending")
        reject_quantized_base(trainer.transformer, model_label="Iris-3B")
        trainer.transformer.requires_grad_(bool(trainer.train_unet)).train()
        trainer.text_encoder.requires_grad_(False).eval()

    def arch_param_groups(self):
        reject_quantized_base(self.trainer.transformer, model_label="Iris-3B")
        parameters = [p for p in self.trainer.transformer.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("Iris full training has no selected parameters")
        return [{"params":parameters,
                 "lr":resolve_component_lr(self.trainer, "unet_lr", label="Iris transformer"),
                 "name":"unet", "component":"unet"}]

    def write_checkpoint(self, step, epoch, output_path):
        from core.models.iris_3b.loader import save_model
        path = Path(output_path)
        if path.is_dir():
            path = path/f"iris_3b_step_{step}.safetensors"
        elif path.suffix != ".safetensors":
            path = Path(str(path)+".safetensors")
        path.parent.mkdir(parents=True, exist_ok=True)
        return Path(save_model(self.trainer.transformer, self.trainer.iris_3b_config,
                               path, dtype=getattr(self.trainer, "output_dtype", None),
                               extra_metadata={"step":str(step), "epoch":str(epoch)}))
