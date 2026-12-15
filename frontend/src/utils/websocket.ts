export interface CFGMetrics {
  // Primary metrics
  relative_diff: number;
  snr: number;

  // L2 norms (for reference)
  uncond_norm: number;
  text_norm: number;
  diff_norm: number;

  // Statistics
  uncond_mean: number;
  text_mean: number;
  diff_mean: number;
  uncond_std: number;
  text_std: number;
  diff_std: number;

  guidance_scale_requested?: number;
  guidance_scale_effective?: number[];
  cfg_extra_update_rms_before?: number[];
  cfg_extra_update_rms_after?: number[];
  guidance_scale: number;
  timestep: number;
  step: number;
  sigma?: number;
}

/** `subProgress` (0..1) is the fraction of the *in-progress* step that is done.
 *  Optional: only architectures whose steps are long enough to sub-report it
 *  (currently minimax_h3 video) send it. */
type ProgressCallback = (step: number, totalSteps: number, message: string, previewImage?: string, cfgMetrics?: CFGMetrics, subProgress?: number, partitionActual?: unknown, origin?: GenerationOrigin) => void;

/** Which generation a message belongs to. Absent on non-generation progress
 *  (dataset scans, training previews). See backend/api/WS_PROTOCOL.md. */
export interface GenerationOrigin {
  // Per backend process; generation ids restart when it changes.
  serverId: string | null;
  generationId: number;
  generationType: string;
  clientRequestId: string | null;
}

interface GenerationEventBase {
  server_id: string | null;
  generation_id: number;
  generation_type: string;
  client_request_id: string | null;
}

export type GenerationLifecycleEvent =
  | (GenerationEventBase & { type: "generation_started"; started_at: string })
  | (GenerationEventBase & {
      type: "generation_completed";
      media_kind: "image" | "video" | "audio" | "text";
      result: { image_id?: number; filename?: string; seed?: number; latent_id?: string };
      warnings: Array<{ code?: string | null; message: string }>;
    })
  | (GenerationEventBase & { type: "generation_failed"; error: string });

export function generationOriginOf(data: { server_id?: unknown; generation_id?: unknown; generation_type?: unknown; client_request_id?: unknown }): GenerationOrigin | undefined {
  if (typeof data.generation_id !== "number") return undefined;
  return {
    serverId: typeof data.server_id === "string" ? data.server_id : null,
    generationId: data.generation_id,
    generationType: typeof data.generation_type === "string" ? data.generation_type : "",
    clientRequestId: typeof data.client_request_id === "string" ? data.client_request_id : null,
  };
}

interface TrainingMetrics {
  run_id: number;
  step: number;
  loss: number;
  recon_loss?: number;
  // Bespoke arch/method-specific per-step scalars keyed by name (REPA, outpaint
  // gen_loss, …). Live equivalent of the DB extra_metrics channel.
  extra_metrics?: Record<string, number>;
  learning_rate?: number;
  grad_norm?: number;
  grad_norm_text_encoder?: number;
  grad_norm_text_encoder_1?: number;
  grad_norm_text_encoder_2?: number;
  grad_norm_unet?: number;
  grad_norm_vision_encoder?: number;
  epoch?: number;
  resume_seq?: number;
}

/** A structured notice from a training run — a setting that was overridden,
 *  ignored, or is not implementable on the path the run chose. Not a log tail:
 *  ordinary trainer stdout never arrives here. See backend/api/WS_PROTOCOL.md. */
export interface TrainingLogMessage {
  run_id: number;
  level: "info" | "warning" | "error";
  message: string;
  code?: string;
  resources?: Array<{ kind: string; label: string; path: string }>;
}

export interface FpFnScatterData {
  fp: number[];
  fn: number[];
  n_pos: number[];
  n_tags: number;
  total_images: number;
}

export interface TaggerMetrics {
  run_id: string;
  event: "step" | "epoch" | "train_f1";
  step: number;
  resume_seq?: number;
  epoch?: number;
  loss?: number;
  lr?: number;
  f1?: number;
  train_f1?: number;
  threshold?: number;
  progress?: number;
  precision?: number;
  recall?: number;
  fp_fn_scatter?: FpFnScatterData;
}

export interface DatasetScanProgress {
  scope: "tagger" | "training";
  run_id: string | number;
  dataset_id: number;
  dataset_name?: string;
  /** "scan_start" – this dataset's skippable window opened (Skip button on);
   *  "drift_walk" – walking the directory tree;
   *  "drift_done" – walk finished, report counts;
   *  "rescan" – running full /datasets/scan;
   *  "cleanup" – cleaning orphan latent cache (LoRA only; not cancellable);
   *  "skipped" – user skipped this dataset's rescan;
   *  "scan_end" – skippable window closed (Skip button off). */
  phase: "scan_start" | "drift_walk" | "drift_done" | "rescan" | "cleanup" | "skipped" | "scan_end";
  files_walked?: number;
  items_in_db?: number;
  items_missing?: number;
  items_new?: number;
  message?: string;
}

type TrainingMetricsCallback = (metrics: TrainingMetrics) => void;
type TrainingLogCallback = (event: TrainingLogMessage) => void;
type TaggerMetricsCallback = (metrics: TaggerMetrics) => void;
type DatasetScanProgressCallback = (progress: DatasetScanProgress) => void;
type GenerationEventCallback = (event: GenerationLifecycleEvent) => void;

class ProgressClient {
  private eventSource: EventSource | null = null;
  private callbacks: Set<ProgressCallback> = new Set();
  private trainingMetricsCallbacks: Set<TrainingMetricsCallback> = new Set();
  private trainingLogCallbacks: Set<TrainingLogCallback> = new Set();
  private taggerMetricsCallbacks: Set<TaggerMetricsCallback> = new Set();
  private datasetScanProgressCallbacks: Set<DatasetScanProgressCallback> = new Set();
  private generationEventCallbacks: Set<GenerationEventCallback> = new Set();
  // Fired when the backend WebSocket behind the SSE relay opens ("connected"):
  // nothing is replayed, so subscribers resync state.
  private connectCallbacks: Set<() => void> = new Set();
  private reconnectTimer: NodeJS.Timeout | null = null;
  // Timestamp of the last message of ANY type (including "ping"), used as a
  // liveness signal by long-running generation requests -- see api.ts's
  // postGenerationRequest(). The server sends a "ping" every 30s whenever no
  // real message went out, so this is a heartbeat even during phases (text
  // encode, VAE decode) that emit no "progress" message of their own.
  private lastMessageAt = 0;

  connect() {
    if (this.eventSource && this.eventSource.readyState !== EventSource.CLOSED) {
      console.log('[SSE] Already connected or connecting, skipping');
      return;
    }

    if (this.eventSource) {
      console.log('[SSE] Closing existing connection');
      this.eventSource.close();
      this.eventSource = null;
    }

    // Connect to Next.js API route which will proxy to backend WebSocket
    // This works for both localhost and external network access
    const sseUrl = '/api/progress';
    console.log(`[SSE] Connecting to ${sseUrl}`);

    this.eventSource = new EventSource(sseUrl);

    this.eventSource.onopen = () => {
      console.log("[SSE] Connected successfully");
      // Count "just connected" as activity so a caller checking
      // msSinceLastMessage() right after connect() doesn't see the
      // no-message-yet Infinity and mistake it for staleness.
      this.lastMessageAt = Date.now();
    };

    this.eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        this.lastMessageAt = Date.now();

        if (data.type === "progress") {
          // Log without base64 data to avoid console spam. Sub-step ticks are
          // not logged at all: there are up to 8 of them per step and they carry
          // nothing the step line does not already say.
          if (data.sub_progress === undefined) {
            const preview_length = data.preview_image ? data.preview_image.length : 0;
            console.log(`[SSE] Progress: ${data.step}/${data.total_steps}, preview: ${preview_length > 0 ? `${preview_length} chars` : 'none'}, CFG metrics: ${!!data.cfg_metrics}`);
          }

          this.callbacks.forEach((callback) => {
            callback(data.step, data.total_steps, data.message, data.preview_image, data.cfg_metrics, data.sub_progress,
              data.partition_actual !== undefined ? data.partition_actual : data.anima_partition_actual,
              generationOriginOf(data));
          });
        } else if (data.type === "generation_started" || data.type === "generation_completed" || data.type === "generation_failed") {
          if (typeof data.generation_id === "number") {
            this.generationEventCallbacks.forEach((callback) => callback(data as GenerationLifecycleEvent));
          }
        } else if (data.type === "training_metrics") {
          // Training metrics: loss, recon_loss, learning_rate
          console.log(`[SSE] Training metrics: run_id=${data.run_id}, step=${data.step}, loss=${data.loss?.toFixed(6) || 'N/A'}`);

          const metrics: TrainingMetrics = {
            run_id: data.run_id,
            step: data.step,
            loss: data.loss,
            recon_loss: data.recon_loss,
            extra_metrics: data.extra_metrics,
            learning_rate: data.learning_rate,
            grad_norm: data.grad_norm,
            grad_norm_text_encoder: data.grad_norm_text_encoder,
            grad_norm_text_encoder_1: data.grad_norm_text_encoder_1,
            grad_norm_text_encoder_2: data.grad_norm_text_encoder_2,
            grad_norm_unet: data.grad_norm_unet,
            grad_norm_vision_encoder: data.grad_norm_vision_encoder,
            epoch: data.epoch,
            resume_seq: data.resume_seq,
          };

          this.trainingMetricsCallbacks.forEach((callback) => {
            callback(metrics);
          });
        } else if (data.type === "training_log") {
          const ev: TrainingLogMessage = {
            run_id: data.run_id,
            level: data.level,
            message: data.message,
            code: data.code,
          };
          this.trainingLogCallbacks.forEach((cb) => cb(ev));
        } else if (data.type === "tagger_metrics") {
          const metrics: TaggerMetrics = {
            run_id: data.run_id,
            event: data.event,
            step: data.step,
            resume_seq: data.resume_seq,
            epoch: data.epoch,
            loss: data.loss,
            lr: data.lr,
            f1: data.f1,
            train_f1: data.train_f1,
            threshold: data.threshold,
            progress: data.progress,
            precision: data.precision,
            recall: data.recall,
            fp_fn_scatter: data.fp_fn_scatter,
          };
          this.taggerMetricsCallbacks.forEach((cb) => cb(metrics));
        } else if (data.type === "dataset_scan_progress") {
          const ev: DatasetScanProgress = {
            scope: data.scope,
            run_id: data.run_id,
            dataset_id: data.dataset_id,
            dataset_name: data.dataset_name,
            phase: data.phase,
            files_walked: data.files_walked,
            items_in_db: data.items_in_db,
            items_missing: data.items_missing,
            items_new: data.items_new,
            message: data.message,
          };
          this.datasetScanProgressCallbacks.forEach((cb) => cb(ev));
        } else if (data.type === "connected") {
          this.connectCallbacks.forEach((callback) => callback());
        } else if (data.type === "ping") {
          // Heartbeat from server — keep NAT/VPN tunnel alive, no action needed
        } else if (data.type === "error") {
          console.error("[SSE] Error from server:", data.message);
        } else if (data.type === "closed") {
          console.log("[SSE] Backend WebSocket closed:", data.reason);
          this.handleDisconnect();
        }
      } catch (error) {
        console.error("[SSE] Failed to parse message:", error);
      }
    };

    this.eventSource.onerror = (error) => {
      console.error("[SSE] Error:", error);
      this.handleDisconnect();
    };
  }

  private handleDisconnect() {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }

    // Auto-reconnect after 3 seconds
    if (!this.reconnectTimer) {
      this.reconnectTimer = setTimeout(() => {
        console.log("[SSE] Attempting to reconnect...");
        this.reconnectTimer = null;
        this.connect();
      }, 3000);
    }
  }

  disconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
  }

  /** True while the SSE channel to the backend is open (i.e. its heartbeat
   *  is a meaningful liveness signal right now). */
  isConnected(): boolean {
    return !!this.eventSource && this.eventSource.readyState === EventSource.OPEN;
  }

  /** ms since any message (including a "ping") was last received. Infinity
   *  if none has ever arrived on this connection. */
  msSinceLastMessage(): number {
    return this.lastMessageAt ? Date.now() - this.lastMessageAt : Infinity;
  }

  subscribe(callback: ProgressCallback) {
    this.callbacks.add(callback);
  }

  unsubscribe(callback: ProgressCallback) {
    this.callbacks.delete(callback);
  }

  subscribeToTrainingMetrics(callback: TrainingMetricsCallback) {
    this.trainingMetricsCallbacks.add(callback);
  }

  unsubscribeFromTrainingMetrics(callback: TrainingMetricsCallback) {
    this.trainingMetricsCallbacks.delete(callback);
  }

  subscribeToTrainingLog(callback: TrainingLogCallback) {
    this.trainingLogCallbacks.add(callback);
  }

  unsubscribeFromTrainingLog(callback: TrainingLogCallback) {
    this.trainingLogCallbacks.delete(callback);
  }

  subscribeToTaggerMetrics(callback: TaggerMetricsCallback) {
    this.taggerMetricsCallbacks.add(callback);
  }

  unsubscribeFromTaggerMetrics(callback: TaggerMetricsCallback) {
    this.taggerMetricsCallbacks.delete(callback);
  }

  subscribeToDatasetScanProgress(callback: DatasetScanProgressCallback) {
    this.datasetScanProgressCallbacks.add(callback);
  }

  unsubscribeFromDatasetScanProgress(callback: DatasetScanProgressCallback) {
    this.datasetScanProgressCallbacks.delete(callback);
  }

  subscribeToGenerationEvents(callback: GenerationEventCallback) {
    this.generationEventCallbacks.add(callback);
  }

  unsubscribeFromGenerationEvents(callback: GenerationEventCallback) {
    this.generationEventCallbacks.delete(callback);
  }

  subscribeToConnect(callback: () => void) {
    this.connectCallbacks.add(callback);
  }

  unsubscribeFromConnect(callback: () => void) {
    this.connectCallbacks.delete(callback);
  }
}

// Export with same name for backwards compatibility
export const wsClient = new ProgressClient();

// Export types
export type { TrainingMetrics, TrainingMetricsCallback, TaggerMetricsCallback, TrainingLogCallback };
