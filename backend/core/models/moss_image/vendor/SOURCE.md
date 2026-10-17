# Vendored MOSS-Image source

`pipeline_moss_image.py` originates from
OpenMOSS-Team/MOSS-Image-Base revision
`1ceede80badddd6a7812069619edaa5633587192`.
Source: https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/1ceede80badddd6a7812069619edaa5633587192/pipeline_moss_image.py

Apache-2.0. LICENSE is retained from OpenMOSS/MOSS-Image code revision
`c1355e6b1986dfe8fba3c0455783a05899212342`.
Source: https://github.com/OpenMOSS/MOSS-Image/blob/c1355e6b1986dfe8fba3c0455783a05899212342/LICENSE

Modifications: activation casts resolve the original Linear compute dtype through shared adapter wrappers, preserving floating behavior and avoiding INT8 activation casts. Optional non-reentrant joint-block gradient checkpointing is disabled for inference and by default.
The optional joint-stream U-Net branch delegates to the architecture adapter and shared residual runtime; without a topology the native block path remains unchanged. The supplied pipeline class remains a reference; SushiUI uses its dedicated backend. Explicit optional native Control arguments add image-only residuals before joint blocks; no-Control execution retains its original path.

Mutable training block swap forces non-reentrant checkpoint replay for the streamed tail, independently of a configured resident checkpoint prefix. Closed conductors do not change the prefix policy.

Dense attention now delegates to `core.attention` after the unchanged RoPE and
Q/K dtype casts. Caption-refinement and joint blocks carry per-module backend
selection; their train/eval state sets the shared backward/fallback policy.
