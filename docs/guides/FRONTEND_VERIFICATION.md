# Frontend verification

Agents run frontend type-checks and production builds when practical. Earlier
owner-only wording is superseded by this procedure and `AGENTS.md`. Historical
audit statements that a check was not run remain historical evidence.

## Commands

From `frontend/`, using its installed dependencies:

```powershell
npm run type-check
npm run test:contracts
npm run verify
npm run verify -- --build
```

On Windows, use `npm.cmd` for the same commands if PowerShell blocks `npm.ps1`.

`type-check` runs the repository's TypeScript configuration with no emit and no
incremental cache writes. `test:contracts` exercises numeric input handlers,
cache restoration, metric selection, mask validation and SSE cancellation using
local fixtures. It performs no generation or real WebSocket connection.
`verify` checks an isolated copy of the current working
frontend. `--build` also runs the installed Next production build, including its
normal lint/type gates, even if the preceding standalone type-check failed.
These commands do not start or restart servers or make a deployment.

The isolated runner copies tracked and non-ignored untracked frontend files,
including uncommitted changes. Deleted files stay absent. It links the existing
`node_modules`, copies generated `next-env.d.ts` if present, and creates a fresh
project and `.next` under ignored `outputs/frontend-verification/check-*/`.
Only build-worker parallelism is overridden to two workers; compiler and
lint checks remain enabled. The serving frontend's source, configuration and
`.next` are not modified by the checks. Ignored `.env` files and stale generated
`.next/types` are not copied; process environment variables are inherited.
An environment-dependent check must record that boundary explicitly.

Serving the result is separate from these checks: start.bat builds the production
frontend at startup when the build fingerprint changed, and Settings → Restart
Frontend (`POST /system/restart-frontend`) stops the running `next start`, rebuilds
when the fingerprint changed (or when forced), keeping the previous build until the
new one succeeds, and starts it again. An agent may call it without asking (owner
decision, 2026-12-16), but only after `npm run verify -- --build` passed and the
frontend change is committed.

Logs and `report.json` remain beside the isolated project. A nonzero check makes
the runner fail; unchanged pre-existing diagnostics never turn a failed full
check into a pass. Dependencies must already be installed. Do not use `npx`
downloads, upgrade packages, disable lint/type validation, or loosen TypeScript
settings to obtain a green result.

## Failure handling

1. Run type-checking for frontend changes and a full isolated build when practical.
   Continue source review of API types, defaults, submit/restore/preset paths,
   asynchronous cancellation and error handling.
2. If execution is denied by the sandbox (for example a worker cannot spawn),
   retry the same check with the required execution permission. Record genuine
   dependency, memory, permissions or platform failures separately from code errors.
3. Fix errors introduced by the current change. For existing failures, compare
   diagnostics against the relevant base revision using the same dependencies,
   compiler options and environment. Report both the overall failure and whether
   new errors were introduced. Do not expand unrelated repair scope silently.
4. Report source review, type-check, production build and browser operation as
   separate results. Only exit code 0 confirms a check passed. A successful bundle
   compilation followed by a failed lint/type phase is a failed full build.

Missing owner confirmation no longer blocks executing checks. Ask for owner
intervention only when a concrete remaining dependency requires it, such as
unavailable execution access, installation changes or authenticated browser
acceptance. Existing unrelated errors need not stop backend/API implementation.

The [2026-10-18 verification and repair audit](../audits/FRONTEND_VERIFICATION_20261018.md)
records the initial failures and subsequent successful type-check/full build.

For a worktree on a different Windows drive from its reused dependencies, set
`SUSHIUI_FRONTEND_VERIFY_OUTPUT_ROOT` to an ignored verification directory on
the dependency drive. Source selection still uses the current worktree; only
the isolated output moves. This avoids Next/Webpack constructing cross-drive
relative entry paths. No dependencies or serving `.next` files are changed.
