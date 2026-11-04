const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const root = path.resolve(__dirname, '../src/components/training');
const formText = fs.readFileSync(path.join(root, 'TrainingConfig.tsx'), 'utf8');
const form = ts.createSourceFile('TrainingConfig.tsx', formText, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const definitions = ts.createSourceFile('definitions.tsx', fs.readFileSync(path.join(root, 'trainingConfigDefinitions.tsx'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
function declaration(source, name) {
  let found;
  function walk(node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(source) === name) found = node;
    ts.forEachChild(node, walk);
  }
  walk(source);
  assert.ok(found, name);
  return found.initializer;
}
function transpile(text) {
  return ts.transpileModule(text, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
}
const moduleContext = { exports: {} };
vm.runInNewContext(transpile(fs.readFileSync(path.join(root, 'trainingParams.ts'), 'utf8')), moduleContext);
const plumbing = moduleContext.exports;
const restore = declaration(form, 'applyParamsToState').arguments[0];
function restored(incoming) {
  let state = { full_finetune_dequantize_int8_base: false, training_export_format: 'none', sample_prompts: [{ prompt: 'default' }] };
  const context = { PARAM_KEYS: plumbing.PARAM_KEYS };
  for (const name of new Set(restore.getText(form).match(/\bset[A-Z]\w*/g))) context[name] = () => {};
  for (const name of new Set(restore.getText(form).match(/\b\w+Ref\b/g))) context[name] = { current: null };
  context.setParams = update => { state = update(state); };
  context.incoming = incoming;
  vm.runInNewContext(transpile(`const restore = ${restore.getText(form)}; restore(incoming);`), context);
  return JSON.parse(JSON.stringify(state));
}

test('all defaulted form fields have a restore path', () => {
  const defaults = declaration(definitions, 'DEFAULT_PARAMS');
  const explicit = new Set(Array.from(restore.getText(form).matchAll(/incoming\.([a-z0-9_]+)/g), m => m[1]));
  const missing = defaults.properties.map(p => p.name?.getText(definitions)).filter(name => name && !plumbing.PARAM_KEYS.includes(name) && !explicit.has(name));
  assert.deepEqual(missing, []);
});

test('the full API request surface has a restore path or explicit separate owner', () => {
  const api = fs.readFileSync(path.resolve(root, '../../utils/api.ts'), 'utf8').split('export interface TrainingRunCreateRequest')[1].split('\n}')[0];
  const explicit = new Set(Array.from(restore.getText(form).matchAll(/incoming\.([a-z0-9_]+)/g), m => m[1]));
  const separate = new Set(['dataset_id', 'network_type', 'vae_config']);
  const missing = Array.from(api.matchAll(/^  ([a-z0-9_]+)\??:/gm), m => m[1]).filter(key =>
    !plumbing.PARAM_KEYS.includes(key) && !explicit.has(key) && !separate.has(key)
    && !(key.startsWith('qwen_partition_') && plumbing.PARAM_KEYS.includes(key.replace('qwen_partition_', 'dit_partition_'))));
  assert.deepEqual(missing, []);
});

test('edit restoration and preset transport preserve nondefault Full and Chimera fields', () => {
  const incoming = {
    full_finetune_dequantize_int8_base: true, training_export_format: 'int8_convrot', vae_swap_token_policy: 'preserve_nd',
    chimera_flow_version: 'v2', chimera_v2_parameterization: 'centered',
    chimera_v2_latent_mean: [0.1, 0.2], chimera_v2_latent_centered_second_moment: [1.1, 1.2],
    chimera_v2_calibration: { source: 'saved' }, qwen_convrot_training_forward: 'dequant',
  };
  for (const [key, value] of Object.entries(incoming)) {
    const state = restored(incoming);
    assert.deepEqual(state[key], value, key);
    assert.deepEqual(JSON.parse(JSON.stringify(plumbing.passThroughParams(state)[key])), value, key);
    assert.deepEqual(JSON.parse(JSON.stringify(plumbing.presetConfigToParams(incoming)[key])), value, key);
  }
});

test('explicit empty sample prompts do not turn into default prompts', () => {
  assert.deepEqual(restored({ sample_prompts: [] }).sample_prompts, []);
  assert.deepEqual(restored({}).sample_prompts, [{ prompt: 'default' }]);
});

test('independent Anima experiments survive edit, preset and request transport with false and zero controls', () => {
  const incoming = {
    anima_experiment_reference_path: '/synthetic/start.safetensors', anima_experiment_seed: 77,
    anima_mlp_constraint_enabled: false, anima_fuse_pointwise: true,
    anima_mlp_constraint_scope: 'middle', anima_mlp_constraint_radius: .005,
    anima_cfg_penalty_enabled: true, anima_cfg_penalty_weight: 0, anima_cfg_pair_probability: .5,
    anima_cfg_reference_scale: 7, anima_cfg_reference_step: .05, anima_cfg_penalty_max_rms: .025,
    anima_input_jitter_mode: 'aligned', anima_input_jitter_strength: 0,
  };
  const state = restored(incoming);
  for (const [key, value] of Object.entries(incoming)) {
    assert.deepEqual(state[key], value, key);
    assert.deepEqual(plumbing.passThroughParams(state)[key], value, key);
    assert.deepEqual(plumbing.presetConfigToParams(incoming)[key], value, key);
  }
});

test('restore marks bundle default ownership before delayed schema effects', () => {
  const context = { PARAM_KEYS: plumbing.PARAM_KEYS, incoming: { base_model_path: 'saved-model' } };
  for (const name of new Set(restore.getText(form).match(/\bset[A-Z]\w*/g))) context[name] = () => {};
  for (const name of new Set(restore.getText(form).match(/\b\w+Ref\b/g))) context[name] = { current: null };
  vm.runInNewContext(transpile(`const restore = ${restore.getText(form)}; restore(incoming);`), context);
  assert.equal(context.lastBundleVaeModelRef.current, 'saved-model');
});

test('late capability and optimizer effects cannot rewrite a restored recipe', () => {
  const effects = [];
  function walk(node) {
    if (ts.isCallExpression(node) && node.expression.getText(form) === 'useEffect') {
      const callback = node.arguments[0];
      if (/unsupportedTrainingMethod\(trainingMethod\)|!adapterAlgorithmChoices\.includes|if \(blockSwapUnsupported\)|if \(isSDOrSDXLModel\(baseModelPath\)\)|const startsNewContract|const config = OPTIMIZER_CONFIGS/.test(callback.getText(form))) effects.push(callback);
    }
    ts.forEachChild(node, walk);
  }
  walk(form);
  assert.equal(effects.length, 6);
  for (const effect of effects) {
    const context = {
      preservingRestoredRecipe: true, capabilitiesReady: true,
      restoringFromYAMLRef: { current: false },
      restoredRecipeRef: { current: { optimizer: 'adamw' } }, optimizer: 'adamw',
      updateParam: () => assert.fail('saved parameter was rewritten'),
    };
    vm.runInNewContext(transpile(`const effect = ${effect.getText(form)}; effect();`), context);
  }
});


test('Control TE branch recipe survives delayed architecture discovery in request construction', () => {
  const callback=declaration(form,'getRequestData').arguments[0];
  const keys=['lora_rank','lora_alpha','lora_dtype','adapter_algorithm','weight_decompose','adapter_config'];
  const expressions={};
  function walk(node) {
    if(ts.isPropertyAssignment(node) && keys.includes(node.name.getText(form))) expressions[node.name.getText(form)]=node.initializer.getText(form);
    ts.forEachChild(node,walk);
  }
  walk(callback);
  const input={lora_rank:7,lora_alpha:5,lora_dtype:'fp32',adapter_algorithm:'lokr',weight_decompose:false,adapter_config:{factor:4}};
  for(const isMossImageModel of [false,true]) for(const trainTextEncoder of [false,true]) for(const trainImageEncoder of [false,true]) {
    const context={trainingMethod:'controlnet',isMossImageModel,trainTextEncoder,trainImageEncoder,params:input};
    const declarations=['controlTextRecipe','mossControlText','adapterTraining','lowRankTraining','lowRankRequest'].map(name=>`const ${name}=${declaration(form,name).getText(form)};`).join('\n');
    const properties=keys.map(key=>`${key}:(${expressions[key]})`).join(',');
    vm.runInNewContext(transpile(declarations+`\n result={${properties}};`),context);
    for(const key of keys) assert.deepEqual(context.result[key],(trainTextEncoder || isMossImageModel && trainImageEncoder)?input[key]:undefined,key);
  }
});
