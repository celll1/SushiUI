# Iris short native model inspection CPU acceptance (2026-10-12)

## Problem and behavior

Native Iris checkpoints with one/two trunk blocks or a short enabled pixel
stream load correctly but inspection failed with the shared U-Net spec's
three-block minimum. Inspection constructed a configurable topology before
returning basic model metadata. That made a valid native model unavailable to
header inspection and the new Block Swap count UI.

Iris inspection now returns physical stream/config/parameter metadata even
when the streams cannot support configurable U-Net bounds. For such layouts,
initial_spec and hybrid_default_spec are null. Existing default_spec remains
null unless an actual release preset matches. The shared topology validator
keeps its minimum3, maximum4096 and protected first/last boundaries; it is not
weakened to make unsupported rewiring pass. Valid ordinary layouts keep their
previous initializer behavior, and stored invalid topology assertions are
still validated/refused.

OpenAPI is updated first: physical stream counts are positive integers, while
initial_spec is nullable. The frontend type agrees. Editor custom-layout,
interval and add-region helpers guard the missing template. Configure/create
controls are disabled; native inspection remains visible. A restored configure
recipe without a template receives an explicit Inherit checkpoint remedy.
No recipe is silently rewritten. No API input/default or generation/training
algorithm changes are introduced.

## Evidence

Six cases cover native depth1/2/3 × pixel enabled/disabled. Each writes and
loads a real tiny checkpoint and compares every state tensor exactly before
forbidding checkpoint payload reads for ASGI header inspection. The route
returns200 with actual physical block counts, including the valid three-block
main-only initializer and null templates for unsupported short streams.
The test checks OpenAPI nullable declaration and feeds each real API response
to four Node tests that execute the actual TSX builders/guards/options/effect.
These prove missing-template safety, no restored-recipe mutation, preserved
supported builders and configure-error versus native-inherit behavior.

Related regression:58 Python tests passed in34.57s, including six new cases,
header/sharded inspection, physical-count-to-frontend and rewiring regressions.
All six new cases run four Node tests with zero skips; a standalone final-text
Node run passes4 as well. Changed backend files compile and real API/training
imports complete under repo Python with CUDA triggers stubbed. CUDA remains
uninitialized. The only warning is existing anyio assertion rewriting.

Static UI review covers nullable types, every initial_spec dereference,
model/method changes, disabled controls, restored configuration, inspection
status and preserved native memory counts. TS/TSX parsing passes. Owner
build/type-check/browser acceptance remains pending. This is load/inspection/
UI guard evidence, not generation/training numerical acceptance for every
short layout or relaxed U-Net eligibility. Existing independent runtime
receipts retain their own scope. Main's checkout is unchanged.
