# MOSS per-generation native VAE override

The existing VAE selector and `vae_path` generation parameters now reach MOSS.
Native models accept an AutoencoderKLFlux2 Diffusers directory or an exact
selected standalone safetensors file with an adjacent config.json. File loading
uses that file's tensor state, even if the same directory contains canonical
Diffusers weights for another codec. Loading is local-only, FP32 and staged on
CPU; no weights are downloaded and API defaults remain unchanged.

The compatibility gate reads the actual loaded VAE and candidate config instead
of architecture guesses from directory names. It checks raw/packed channel
agreement, 8x spatial codec and RGB geometry before loading; loaded normalization
statistics must have the packed width, finite means/nonnegative variances and
positive finite epsilon. Strict standalone state loading rejects missing or
unexpected tensors. Compatible encoder-trained VAE provenance still warns that
the original diffusion/adapter latent distribution can differ.

A saved codec identity/declaration, latent bridge, native IO or local refiner
binds a specific codec. These models refuse request-time substitution before
candidate loading. Their supported route remains an explicit decoder-only
rebind export. This feature does not migrate training codecs or change adapter
identity rules.

A successful replacement preserves the original component once, including
successive A-to-B selections. Clearing the selection restores that exact object.
If loading a second replacement fails, the original is restored before the
existing warning-and-fallback path continues. The selected replacement is never
published before validation. Generation's existing residency and cancellation
cleanup operate on the currently selected VAE.

All four image operations expose `moss_image_actual.vae_override`: requested and
active paths, applied selection, class, raw channels and precision. Applied means
component selection, not that a passthrough edit necessarily invoked the codec.
PNG metadata redacts paths to names under the existing privacy contract; the DB
keeps full paths for local restoration. The existing selector retains its
loading, missing/filtered selection and fetch-failure behavior, and now explains
the MOSS codec boundary. No parameter, default or state-transition code is added.

CPU acceptance uses actual small MOSS/Qwen/Flux2 components, actual manager
methods, ASGI endpoints, SQLite and PNG saves. It covers directory/file selection,
exact selected tensors, original restoration, successive replacements, all four
operations, invalid class/channels/stride/RGB/config, corrupt state/normalization,
warning provenance and saved-codec refusal. Independent direct-component oracles
use the same FP32 weights and latent inputs. Equal CPU weights first diverge by
5.96e-8 at the attention output Linear, with full decoder differences observed up
to 4.42e-6 even after independently rebuilding the reference, disabling MKLDNN
and matching eval/no-grad/frozen state. The new oracle therefore uses FP32
atol/rtol 1e-5 and at most one uint8 code difference; exact weight equality and
restored-original image equality are checked separately. Earlier diagnostic
failures are retained and are not counted as successful runs.

The final machine receipt（非公開証跡） records test,
frontend and cleanup results. Py_compile and real API/trainer imports run with
CUDA initialization stubbed; CUDA remains uninitialized. GPU quality, memory,
speed, official-weight full generation, browser operation and unlisted feature
combinations remain pending. Main was inspected read-only at f88332a61; its
existing frontend/.package_hash modification was preserved.

Final acceptance covers 172 distinct CPU cases: 167-case generation/override/
rebind regression plus a 42-case final stride-gate/census run (overlap counted
once). Frontend contracts pass 49 cases, type-check reports zero diagnostics and
the isolated production build exits 0. Browser operation remains untested.

Owner-authorized cleanup removed 2,330 synthetic-weight/build files totaling
1,988,644,526 logical bytes. All 3,759 protected paths remain, with 3,758 regular
file hashes verified. The nine roots retain 13,307,921 bytes of configuration,
source, input and logs/reports. Metadata from 2,172 weight headers is retained
under the ignored main local audit directory; both deletion batches, fresh dry
runs and ledger/CSV measurements are preserved. Deployed weights, source
worktrees, shared dependencies and main source were preserved.
