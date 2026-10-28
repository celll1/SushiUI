# Generation override visibility — 2026-10-28

Anima generation was rejected because the request selected an SDXL-only PiD
decoder while the loaded model had16 latent channels. The backend's refusal is
correct. Generation parameters persist across model changes, and the override
selector was hidden behind the Components tab and a collapsed details section.
The only cross-tab indication was a count/tooltip, making the active override
easy to miss while the resident VAE was displayed elsewhere.

## Change and ownership

- Shared `GenerationOverrideSummary` renders outside the model-workspace scroll
  area and tabs for txt2img, img2img, inpaint and outpaint. It shows selected VAE/TE
  overrides, with explicit clear buttons using the existing parent param setters.
- `vaeCompatibility.ts` shares frontend filtering/warnings. PiD requires both
  SDXL and4 channels: SD1.5/4ch and Anima/4ch are rejected as the backend does.
  Ordinary VAE channel matching and fallback behavior are retained.
- A selected incompatible candidate remains visible and emits a warning even
  with the compatibility filter disabled. Its selection is not silently cleared.
  Missing candidates and failed candidate-list requests remain distinguishable.
- Known PiD filenames can warn before the lazy Components tab mounts. Resolved
  candidate kind is bound to its path, so an old PiD kind cannot leak into a newly
  restored non-PiD path while the tab is unmounted.
- The visible **Use model VAE** button clears only `vae_path`; existing panel
  persistence stores that choice. Decoder flags and other generation settings are
  retained, and are ignored by the backend when no PiD override is selected.

No backend, REST schema, central default, training configuration or model weight
was changed. Direct requests with an incompatible PiD still receive400. A
previously selected PiD remains selected until the user clears or replaces it.

## Verification

Frontend contracts **91 PASS**, TypeScript exit0, isolated production build exit0
including the normal lint/type gates. New cases cover the PiD arch/channel matrix,
unknown metadata, ordinary VAE behavior, early filename detection, cross-tab
visibility, explicit clear callbacks and disabled states. The first check attempt
had no worktree dependencies; it failed before validation. Reusing the installed
main node_modules through a junction resolved that infrastructure issue without
installing packages. All logs are retained locally; serving .next was untouched.

Source review covered all four panels' shared component callbacks, request paths,
stored params, lazy mounting, cancellation/loading behavior and the backend
refusal. The available in-app browser was on the login page; authenticated browser
acceptance and an actual image generation were not performed. No server restart
was required or issued. Read-only API metadata confirmed Anima/16ch and run185
stopped at139399. The owner's testing hold and paused recovery automation remain
in effect; no stop/start or GPU task was issued for this fix.

To recover the reported selection: use **Use model VAE**, or select
**Components → Generation-only overrides → VAE override → Default (model's VAE)**.
This preserves the loaded Anima model and uses its resident codec.
