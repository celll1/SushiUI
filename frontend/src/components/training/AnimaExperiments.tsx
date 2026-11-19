import type { TrainingRunCreateRequest } from "@/utils/api";

type Props = {
  params: Partial<TrainingRunCreateRequest>;
  defaults: Record<string, unknown> | null;
  available: boolean;
  onChange: (patch: Partial<TrainingRunCreateRequest>) => void;
};

export default function AnimaExperiments({ params, defaults, available, onChange }: Props) {
  const value = (key: keyof TrainingRunCreateRequest) => params[key] ?? defaults?.[key];
  const armed = Boolean(value("anima_mlp_constraint_enabled") || value("anima_cfg_penalty_enabled")
    || value("anima_terminal_mean_enabled") || value("anima_null_prior_enabled")
    || value("anima_input_jitter_mode") && value("anima_input_jitter_mode") !== "off");
  if (!available && !armed) return null;
  const update = (key: keyof TrainingRunCreateRequest, next: unknown) => onChange({ [key]: next });
  const numeric = (key: keyof TrainingRunCreateRequest, label: string, min: number, max?: number) => (
    <label className="block text-xs text-gray-300">{label}
      <input type="number" step={key === "anima_experiment_seed" ? 1 : "any"} min={min} max={max} disabled={!available || !defaults}
        value={value(key) as number ?? ""}
        onChange={event => { if (Number.isFinite(event.target.valueAsNumber)) update(key, event.target.valueAsNumber); }}
        className="mt-1 w-full rounded border border-gray-600 bg-gray-800 p-1" />
    </label>
  );
  const toggle = (key: "anima_mlp_constraint_enabled" | "anima_cfg_penalty_enabled" | "anima_terminal_mean_enabled"
    | "anima_null_prior_enabled", label: string) => (
    <label className="flex gap-2 text-sm text-gray-200">
      <input type="checkbox" checked={Boolean(value(key))}
        disabled={!defaults || !available && !value(key)} onChange={event => update(key, event.target.checked)} />{label}
    </label>
  );
  return (
    <section className="break-inside-avoid space-y-3 rounded border border-amber-800 p-4">
      <h3 className="text-sm font-medium text-amber-200">Experimental Anima Full FT</h3>
      <p className="text-xs text-gray-400">Independent comparisons, off by default. Values are experimental,
        not quality recommendations. Existing runs are not changed. Use a dedicated output directory.</p>
      {!available && <p className="text-xs text-amber-300">Requires Anima velocity Full FT. Disable restored options before using another method.</p>}
      <label className="block text-xs text-gray-300">Immutable starting checkpoint (outside this run output)
        <input value={String(value("anima_experiment_reference_path") ?? "")} disabled={!available}
          onChange={event => update("anima_experiment_reference_path", event.target.value)}
          className="mt-1 w-full rounded border border-gray-600 bg-gray-800 p-1" />
      </label>
      {numeric("anima_experiment_seed", "Independent experiment RNG seed", 0, Number.MAX_SAFE_INTEGER)}
      {toggle("anima_mlp_constraint_enabled", "Constrain MLP weight distance from the starting checkpoint")}
      <div className="grid grid-cols-2 gap-2">
        <label className="text-xs text-gray-300">MLP matrices
          <select value={String(value("anima_mlp_constraint_scope") ?? "")} disabled={!available || !defaults}
            onChange={event => update("anima_mlp_constraint_scope", event.target.value)} className="block w-full bg-gray-800 p-1">
            <option value="middle">Blocks 6–21 (32 matrices)</option><option value="all">All 28 blocks (56 matrices)</option>
          </select>
        </label>
        {numeric("anima_mlp_constraint_radius", "Relative Frobenius radius", 0)}
      </div>
      <p className="text-xs text-gray-500">No extra model evaluations. FP32 CPU reference: 2 GiB for middle MLP,
        3.5 GiB for all. Transfer and projection cost remain. Adam moments are retained.</p>
      {toggle("anima_cfg_penalty_enabled", "Pair caption and empty caption for CFG penalty")}
      <label className="block text-xs text-gray-300">Penalty objective
        <select value={String(value("anima_cfg_penalty_mode") ?? "")} disabled={!available || !defaults}
          onChange={event => update("anima_cfg_penalty_mode", event.target.value)} className="block w-full bg-gray-800 p-1">
          <option value="displacement">Extra Euler displacement, all timesteps</option>
          <option value="terminal_lowfreq">Terminal low-frequency gap, empty caption only</option>
        </select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        {numeric("anima_cfg_penalty_weight", "Penalty weight (0 keeps paired flow control)", 0)}
        {numeric("anima_cfg_pair_probability", "Random pair probability q", 0, 1)}
        {value("anima_cfg_penalty_mode") === "terminal_lowfreq" ? <>
          {numeric("anima_cfg_penalty_sigma_min", "Minimum paired sigma (ramp start)", 0, 1)}
          {numeric("anima_cfg_penalty_pool", "Gap pooling kernel (latent cells)", 1)}
          {numeric("anima_cfg_penalty_gap_cap", "Pooled gap RMS cap at the minimum sigma", 0)}
          {numeric("anima_cfg_penalty_gap_cap_terminal", "Gap cap at sigma 1 (0 keeps it constant)", 0)}
          <label className="text-xs text-gray-300">Hinge shape
            <select value={String(value("anima_cfg_penalty_hinge") ?? "")} disabled={!available || !defaults}
              onChange={event => update("anima_cfg_penalty_hinge", event.target.value)} className="block w-full bg-gray-800 p-1">
              <option value="squared">Squared excess</option>
              <option value="huber">Huber (linear beyond delta)</option>
            </select>
          </label>
          {value("anima_cfg_penalty_hinge") === "huber" && numeric("anima_cfg_penalty_huber_delta", "Huber delta (relative excess)", 0)}
        </> : <>
          {numeric("anima_cfg_reference_scale", "Reference inference CFG", 1)}
          {numeric("anima_cfg_reference_step", "Reference absolute Euler interval", 0)}
          {numeric("anima_cfg_penalty_max_rms", "Reference additional displacement RMS", 0)}
        </>}
      </div>
      {value("anima_cfg_penalty_mode") === "terminal_lowfreq"
        ? <p className="text-xs text-gray-500">Only images with sigma at or above the minimum are paired, so expected DiT work
            is 1 + q times that sigma share. The caption branch is detached; only the empty-caption branch receives the
            penalty, which ramps from 0 at the minimum sigma to 1 at sigma 1. On resume, a paired run may switch to this objective
            and its pair settings may be changed. Same deterministic-path and optimizer requirements as below.</p>
        : <p className="text-xs text-gray-500">All timesteps; no sigma filtering. Expected DiT work is roughly 1+q,
            before batching/swap effects. Both branches receive gradients.</p>}
      <p className="text-xs text-gray-500">Frozen TE, full deterministic path and ordinary delayed optimizer updates
        required; Block Swap/fused backward and auxiliary losses are unsupported. Partition training is supported:
        full-canvas RMS uses an extra survey forward and region gradient replay.</p>
      <label className="block text-xs text-gray-300">Input jitter comparison
        <select value={String(value("anima_input_jitter_mode") ?? "")} disabled={!defaults}
          onChange={event => update("anima_input_jitter_mode", event.target.value)} className="block w-full bg-gray-800 p-1">
          <option value="off">A Ordinary input and time</option>
          <option value="mismatch" disabled={!available}>B Cleaner input, original time label</option>
          <option value="aligned" disabled={!available}>C Cleaner input and matching time label</option>
        </select>
      </label>
      {numeric("anima_input_jitter_strength", "Jitter amplitude a (0 ≤ a &lt; 1; 0 preserves ordinary path)", 0, 1)}
      <p className="text-xs text-gray-500">s = sigma − r sigma (1−sigma), r uniform in [0,a). Endpoints are preserved.
        All partitions and CFG branches share each image’s jitter. B is an intentional mismatched objective,
        not standard flow matching. Lower training loss does not establish better generation.</p>
      {toggle("anima_terminal_mean_enabled", "Remove the shared terminal residual from every row target")}
      {Boolean(value("anima_terminal_mean_enabled")) && <div className="grid grid-cols-3 gap-2">
        {numeric("anima_terminal_mean_sigma_min", "Ramp start sigma", 0, 1)}
        {numeric("anima_terminal_mean_horizon", "Forgetting horizon (terminal rows)", 1)}
        {numeric("anima_terminal_mean_grid", "Shared grid side", 1)}
      </div>}
      <p className="text-xs text-gray-500">At sigma near 1 the residual shared by all captions moves the empty-caption output.
        Removing it keeps that output at the starting model value while caption-specific differences are trained.
        No extra model evaluations. Can be enabled or changed on resume; the correction starts at 0 and grows as the estimate fills.</p>
      {toggle("anima_null_prior_enabled", "Hold the empty-caption prior near sigma 1")}
      {Boolean(value("anima_null_prior_enabled")) && <div className="grid grid-cols-2 gap-2">
        {numeric("anima_null_prior_sigma_min", "Ramp start sigma", 0, 1)}
        {numeric("anima_null_prior_reference_rows", "Reference rows", 1)}
        {numeric("anima_null_prior_horizon", "Forgetting horizon (rows)", 1)}
        {numeric("anima_null_prior_grid", "Shared grid side", 1)}
      </div>}
      <p className="text-xs text-gray-500">Empty-caption rows near sigma 1 stop learning the fine-tuning data mean, and drift of
        their clean estimate from a reference taken from the first such rows is pulled back. Uses caption dropout and CFG pair
        predictions that are already computed. The reference is the model state when the hold starts. Exclusive with the shared
        terminal residual removal above.</p>
    </section>
  );
}
