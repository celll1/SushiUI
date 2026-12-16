import { getGenerationStatus, type FrontendRestartStatus } from "@/utils/api";

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export const FRONTEND_RESTART_ACTIVE = ["stopping", "building", "starting"] as const;
/** Above the backend job's own limits (check, stop, 30 min build, port, 3 min readiness). */
export const FRONTEND_RESTART_DEADLINE_MS = 40 * 60 * 1000;
const STATUS_PATH = "/api/v1/system/restart-frontend/status";
const LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]", "::1"];

export const isFrontendRestartActive = (job: FrontendRestartStatus | null) =>
  job !== null && (FRONTEND_RESTART_ACTIVE as readonly string[]).includes(job.state);

/**
 * The backend's own origin, reachable without the frontend's /api proxy (which stops with the frontend), or null
 * when this page cannot reach it directly (a backend bound to localhost seen from another machine).
 */
export function directBackendOrigin(job: Pick<FrontendRestartStatus, "backend_host" | "backend_port">,
  location: Pick<Location, "hostname" | "protocol"> = window.location): string | null {
  const host = job.backend_host;
  if (host === "0.0.0.0" || host === "::") return `${location.protocol}//${location.hostname}:${job.backend_port}`;
  if (LOCAL_HOSTS.includes(host)) {
    return LOCAL_HOSTS.includes(location.hostname) ? `http://127.0.0.1:${job.backend_port}` : null;
  }
  return `http://${host}:${job.backend_port}`;
}

async function pageServerAnswers(): Promise<boolean> {
  try {
    return (await fetch(window.location.origin + "/", { cache: "no-store" })).status < 500;
  } catch {
    return false;
  }
}

export type FrontendRestartOutcome =
  | { kind: "reload"; job: FrontendRestartStatus }
  | { kind: "ended"; job: FrontendRestartStatus }
  | { kind: "timeout"; job: FrontendRestartStatus; statusUrl: string | null };

/**
 * Follows a started job: its status straight from the backend (when reachable) and whether this page's server
 * answers. Reloads once the job is done and the server answers, or, without the status, once the server answered
 * again after having been down. A failed job ends without a reload (its previous build is served again).
 */
export async function followFrontendRestart(initial: FrontendRestartStatus,
  onUpdate: (job: FrontendRestartStatus) => void, intervalMs = 2000,
  deadlineMs = FRONTEND_RESTART_DEADLINE_MS): Promise<FrontendRestartOutcome> {
  const origin = directBackendOrigin(initial);
  const statusUrl = origin ? origin + STATUS_PATH : null;
  const deadline = Date.now() + deadlineMs;
  let job = initial;
  let statusSeen = false;
  let wasDown = false;
  while (Date.now() < deadline) {
    await sleep(intervalMs);
    if (statusUrl) {
      try {
        const response = await fetch(statusUrl, { cache: "no-store" });
        if (response.ok) {
          job = await response.json();
          statusSeen = true;
          onUpdate(job);
        }
      } catch {
        // Unreachable from this page; fall back to watching the page server.
      }
    }
    const up = await pageServerAnswers();
    wasDown ||= !up;
    // A backend that restarted mid-job reports a fresh state: the job is gone.
    const lost = statusSeen && (job.state === "idle" || job.started_at !== initial.started_at);
    if (job.state === "failed" || job.state === "dev" || lost) return { kind: "ended", job };
    if (up && (job.state === "done" || (!statusSeen && wasDown))) return { kind: "reload", job };
  }
  return { kind: "timeout", job, statusUrl };
}

/** Resolves once a backend process other than `previousServerId` answers, or false after `timeoutMs`. */
export async function waitForNewBackend(previousServerId: string | undefined, timeoutMs = 300_000,
  intervalMs = 2000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    await sleep(intervalMs);
    try {
      const status = await getGenerationStatus();
      if (status.server_id && status.server_id !== previousServerId) return true;
    } catch {
      // Restarting.
    }
  }
  return false;
}
