# Agent frontend verification, 2026-10-18

## Decision and scope

The owner authorizes agents to run frontend type-checks and production builds.
The previous owner-only restriction was a workaround for execution failures,
not a requirement to defer available verification. `AGENTS.md`, the feature
worker instructions and parameter checklist now use
[the common verification procedure](../guides/FRONTEND_VERIFICATION.md).

`frontend/scripts/verify.cjs` checks an isolated copy of the current working
files against installed dependencies. Build output never replaces the serving
`.next`; only worker parallelism is limited to two. Lint/type gates are enabled.
No server restart, dependency installation or package upgrade is performed.

## Actual frontend results

Source revision: `ea07ea44`, including the preceding `d7f753be` structure
transition implementation. Environment: Node v22.17.0, TypeScript 5.9.3 and
Next 14.1.0, using existing local packages.

| Check | Result |
|---|---|
| Standalone TypeScript check | Failed: 320 diagnostics in 26 files, exit 2 |
| Next production bundle compilation | Succeeded |
| Complete Next production build | Failed in type validation, exit 1 |
| Source configuration and serving `.next` | Not changed by verification |

The first build-blocking error is `ModelLoadSection.tsx:339`: an unknown model
metadata value can produce `{}`, which cannot be rendered as a ReactNode.
Other diagnostics include missing API type exports, omitted generation fields
and optional values used where a definite number is required. These are source
errors; the complete frontend has not passed type-checking or a full build.
Stale browser-database warnings do not establish the failure cause and no
dependency update is attempted.

A baseline comparison reconstructs all changed frontend source files from
`20b3bf2c`, before the structure transition feature, using the same compiler,
options, dependencies and project roots. Both revisions produce 320 diagnostics.
The diagnostic multiset adds zero entries after normalizing line shifts and
expanded-object property counts in messages. The topology editor, token-policy
selector and shared parameter plumbing have no diagnostics; the broader
`TrainingConfig.tsx` retains its pre-existing errors. This establishes no new
diagnostics for that feature under this environment, not a successful full check.

Default sandbox execution first denied creation of the dependency junction
with EPERM. The same command completed its checks with the required execution
permission. This infrastructure failure is separate from the source failures.

Machine-local evidence is under
`outputs/frontend-verification/check-Z1RJxn/`: `type-check.log`, `build.log`,
`report.json` and `baseline-comparison.json`.

## Runner verification

Six small repository fixtures pass 35 assertions covering both checks passing,
a type failure followed by a successful build, a build failure, type-only mode,
an invalid option and missing dependencies. Assertions confirm nonzero failure
exits, retained diagnostics, inclusion of uncommitted and untracked source,
omission of deleted/ignored files, and unchanged original configuration,
dependencies and serving output. The runner also passes `node --check`.

The repository-wide errors remain outside this policy/tooling change. Browser
interaction and deployment acceptance are separate from these command results.
