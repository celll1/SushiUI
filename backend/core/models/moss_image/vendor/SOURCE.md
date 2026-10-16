# Vendored MOSS-Image source

`pipeline_moss_image.py` originates from
OpenMOSS-Team/MOSS-Image-Base revision
`1ceede80badddd6a7812069619edaa5633587192`.
Source: https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/1ceede80badddd6a7812069619edaa5633587192/pipeline_moss_image.py

Apache-2.0. LICENSE is retained from OpenMOSS/MOSS-Image code revision
`c1355e6b1986dfe8fba3c0455783a05899212342`.
Source: https://github.com/OpenMOSS/MOSS-Image/blob/c1355e6b1986dfe8fba3c0455783a05899212342/LICENSE

Modification: `_Block.forward` uses the packed Linear `compute_dtype` when present instead of casting activations to INT8 storage dtype. Floating execution is unchanged.
The supplied pipeline is a reference, not a registered SushiUI backend.
