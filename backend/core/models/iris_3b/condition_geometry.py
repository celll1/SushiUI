"""Replay the target's exact PIL transforms on full-viewport Control conditions."""
from dataclasses import dataclass
from PIL import Image


@dataclass(frozen=True)
class IrisConditionGeometry:
    source_size: tuple
    target_size: tuple
    operations: tuple

    def apply(self,image):
        if not self.operations:raise ValueError("Iris condition geometry has no target transforms")
        # Paired sources describe the same viewport even when stored at another size.
        if image.size!=self.source_size and self.operations[0][0]=="crop":
            image=image.resize(self.source_size,Image.Resampling.LANCZOS)
        for kind,values in self.operations:
            if kind=="resize":image=image.resize(values,Image.Resampling.LANCZOS)
            elif kind=="crop":image=image.crop(values)
            else:raise ValueError("Iris condition geometry contains an unknown transform")
        if image.size!=self.target_size:raise ValueError("Iris condition geometry disagrees with target pixels")
        return image
