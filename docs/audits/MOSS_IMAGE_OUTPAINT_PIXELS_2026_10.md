# MOSS outpaint pixel reconciliation

MOSS now executes the eight existing outpaint pixel controls: exposure seam fix,
harmonic membrane and band, tone strength and band, offset propagation, paste
feather, and preserve mode. The public defaults and enum are unchanged. The
previous native path ignored these controls, so existing requests can now have
different edge pixels: in particular, the server's default 24px paste feather
is effective. Strict source preservation requires feather 0 and BDR exact/off.

## Processing contract

Exact mode retains raw decoded keep-side pixels for boundary measurements, then
runs the shared exposure, harmonic, tone and offset corrections before final
paste. The independent paste feather overrides BDR's paste alpha, including
crop-mask Control. Without that override, BDR's codec-scaled alpha remains
restricted by its per-image salient-strip mask. Canvas-flush edges are exempt
from feathering. The deep keep interior remains exact where the selected edge
bands leave an interior.

`vae_reconstruct` uses uniform decoded pixels and skips seam/paste corrections.
`vae_reconstruct_hf` additionally restores source-minus-reference RGB residuals
inside the keep rectangle, with the shared 16px raised-cosine taper (boundary
weight zero; full weight 15px inward). Generated pixels receive no HF residual.
One unnoised reference decode is shared with DC-drift measurement; there is no
additional encode. Residual and weight are retained in CPU float32. Reference
and final RGB use the same Color Flatten/DC space, so DC is not subtracted twice.
Alpha remains the final decode's alpha. HF-only reference failure warns and
records an effective uniform reconstruction fallback; a requested DC measurement
failure remains fatal. Passthrough uses exact input pixels without codec work.

Per-image effective mode, paste policy, changed pixel count, HF status/reference
count and warnings survive HTTP, PNG and database persistence. The gallery shows
effective preserve mode, including fallback. The frontend now exposes the
existing exposure toggle using the schema default. Its transport sends only
provided values, preserving explicit false/zero; it no longer substitutes an
offset strength of 1 or feather 0 for omitted values.

## Verification

The companion CPU receipt（非公開証跡） records
combined regression results, earlier failed runs, log/XML hashes and official
VAE-only checks. Initial legacy pixel oracles assumed ignored seam/feather
settings. Those tests now explicitly disable corrections when measuring strict
paste or a different postprocessor; their pixel assertions are unchanged. New
coverage checks the effective default 24px band and independent feather with
crop Control. Other cases cover all three modes, shared-helper equality,
independent NumPy HF/taper/DC/RGBA oracles, codec counts, reference fallback,
per-image metadata, cancellation, recovery, API/OpenAPI defaults and refusals.

Official deployed VAE-only CPU checks use raw 32-channel latents packed to
128 channels at 1/16 H,W, with a 64x96 image producing [1,128,4,6]. All three
HF/DC/Color Flatten cases match the independent taper oracle within one uint8
level and reproduce the deep known interior exactly. Source weight hashes and
global RNG are unchanged; CUDA is uninitialized. An initial independent oracle
used the wrong taper denominator (16 instead of 15); correcting the oracle to
the documented shared boundary convention resolved that verification failure.

Backend changed files pass py_compile and real API/trainer imports with CUDA
triggers stubbed. Frontend source review covered schema defaults, explicit-zero
transport, reset state, effective receipts and error/fallback display. Contracts
pass 40 cases; isolated type-check and production build exit 0. Browser operation
was not run. The training census remains 410 top-level/450 expanded entries.
Official full-model GPU image quality, memory, speed and visual seam acceptance
remain pending, as do B1/B2/RePaint/B3, commit-front and unpinned previews.

## Probe cleanup

The owner-authorized prior SSC/phase/operator/BDR/regional-attention payloads were
removed only after a fresh file/hash/ownership/process dry run: 11,626 files,
26,632,768,574 logical bytes, no skips. All 19,141 protected manifest paths still
exist; an additional 138 text/config files were excluded from deletion. The
registered roots retain 1,232,355,331 logical bytes of protected assets. Exact
paths, before/after capacity and deletion receipts remain in the ignored shared
local ledger. New probes from this acceptance are separately inventoried;
protected configuration/source/logs remain retained and payload cleanup is only
proposed, without reusing the prior deletion approval.
