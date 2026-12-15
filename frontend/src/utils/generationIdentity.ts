export interface GenerationModelIdentity {
  schema_version: 1;
  server_id: string;
  type: string;
  source: string;
  model_revision: number;
  component_revision: number;
}

export interface GenerationRequestOptions {
  expectedModel?: GenerationModelIdentity;
  cancelVersion?: number;
  // Queue item id, echoed back as `client_request_id` on this generation's progress and lifecycle messages.
  clientRequestId?: string;
}

interface QueueIdentityItem {
  type: string;
  useTrainingModel?: boolean;
  trainingRunId?: number;
  modelIdentity?: {type: string; source: string};
  generationIdentity?: GenerationModelIdentity;
  dispatchOptions?: GenerationRequestOptions;
}

const identityKeys = ["schema_version", "server_id", "type", "source", "model_revision", "component_revision"] as const;
let cancellationVersion = 0;
export const generationCancellationVersion = () => cancellationVersion;
export const noteGenerationCancellation = () => { cancellationVersion++; };

export function cancelledBeforeDispatch(): Error {
  return Object.assign(new Error("Generation cancelled before dispatch"), {code: "generation_cancelled"});
}

export function assertGenerationRequestCurrent(options?: GenerationRequestOptions): void {
  if (options?.cancelVersion !== undefined && options.cancelVersion !== cancellationVersion) throw cancelledBeforeDispatch();
}

export function generationRequestConfig(config: any, options?: GenerationRequestOptions) {
  assertGenerationRequestCurrent(options);
  const headers: Record<string, string> = {};
  if (options?.expectedModel) {
    const header = encodeURIComponent(JSON.stringify(options.expectedModel));
    if (header.length > 8192) throw new Error("Queued model identity exceeds the transport header limit.");
    headers["X-SushiUI-Expected-Model"] = header;
  }
  if (options?.clientRequestId) headers["X-SushiUI-Client-Request-Id"] = options.clientRequestId;
  return Object.keys(headers).length ? {...config, headers: {...config.headers, ...headers}} : config;
}

export function usesInferenceModel(item: QueueIdentityItem): boolean {
  if (["upscale", "iris_downstream"].includes(item.type)) return false;
  return !(item.useTrainingModel && Number.isInteger(item.trainingRunId) && item.trainingRunId! > 0 &&
    ["txt2img", "img2img", "inpaint"].includes(item.type));
}

function identityFromInfo(info: any): GenerationModelIdentity {
  const value = info?.generation_identity;
  if (!value || value.schema_version !== 1 || !/^[0-9a-f]{32}$/.test(value.server_id) ||
      typeof value.type !== "string" || !value.type || typeof value.source !== "string" || !value.source ||
      !Number.isInteger(value.model_revision) || value.model_revision < 0 ||
      !Number.isInteger(value.component_revision) || value.component_revision < 0 ||
      value.type !== info.type || value.source !== info.source) {
    throw new Error("The backend has no stable queued-model identity. Refresh the model; publish the matching backend before queueing.");
  }
  return Object.fromEntries(identityKeys.map(key => [key, value[key]])) as unknown as GenerationModelIdentity;
}

export function captureQueueIdentity(item: QueueIdentityItem, info: any): GenerationModelIdentity | undefined {
  if (!usesInferenceModel(item)) return undefined;
  const actual = identityFromInfo(info);
  if (item.modelIdentity && (item.modelIdentity.type !== actual.type || item.modelIdentity.source !== actual.source)) {
    throw new Error("The selected model changed before queueing. Refresh and queue again.");
  }
  if (item.generationIdentity && identityKeys.some(key => item.generationIdentity![key] !== actual[key])) {
    throw new Error("The queued checkpoint or components changed. Refresh and queue again.");
  }
  return Object.freeze(actual);
}

export function assertQueuedModelIdentity(item: QueueIdentityItem, info: any): void {
  if (!usesInferenceModel(item)) return;
  if (!item.generationIdentity) throw new Error("This request has no frozen model identity. Queue it again.");
  const actual = identityFromInfo(info);
  if (identityKeys.some(key => item.generationIdentity![key] !== actual[key])) {
    throw new Error("The queued checkpoint or TE/VAE components changed. Refresh and queue again.");
  }
}

export function requestOptionsForItem(item: QueueIdentityItem): GenerationRequestOptions | undefined {
  return item.dispatchOptions ?? (item.generationIdentity ? {expectedModel: item.generationIdentity} : undefined);
}

/** Clone mutable configuration while borrowing immutable File/Blob assets. */
export function cloneQueueConfig<T>(value: T, seen = new WeakMap<object, unknown>()): T {
  if (!value || typeof value !== "object" || value instanceof Blob) return value;
  if (seen.has(value)) return seen.get(value) as T;
  if (!Array.isArray(value) && ![Object.prototype, null].includes(Object.getPrototypeOf(value))) return structuredClone(value);
  const copy: any = Array.isArray(value) ? [] : {};
  seen.set(value, copy);
  for (const key of Object.keys(value)) Object.defineProperty(copy, key, {
    value: cloneQueueConfig((value as any)[key], seen), enumerable: true, writable: true, configurable: true,
  });
  return copy;
}
