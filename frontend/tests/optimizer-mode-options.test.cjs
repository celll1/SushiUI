const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../src/components/training');
const source = fs.readFileSync(path.join(root, 'optimizerModeOptions.ts'), 'utf8');
const output = ts.transpileModule(source, {compilerOptions:{module:ts.ModuleKind.CommonJS}}).outputText;
const scope = {exports:{}};vm.runInNewContext(output, scope);
const {unsupportedOptimizerFlags, disabledOptimizerFlags} = scope.exports;
const state = () => ({optimizer_cautious:true,optimizer_schedule_free:true,optimizer_use_radam:true,
  optimizer_state_host_resident:true,optimizer_schedule_free_r:.7,optimizer_schedule_free_weight_lr_power:1.3,
  optimizer_stochastic_rounding:false});
const select = (s,name) => {for(const key of unsupportedOptimizerFlags(name))s[key]=false;return s;};

for(const name of ['adamw','adamw8bit','adafactor','lion8bit']) {
  test(`switch to ${name} clears hidden active modes but retains exponents and explicit rounding off`,()=>{
    const s=select(state(),name);
    assert.deepEqual(s,{optimizer_cautious:false,optimizer_schedule_free:false,optimizer_use_radam:false,
      optimizer_state_host_resident:false,optimizer_schedule_free_r:.7,optimizer_schedule_free_weight_lr_power:1.3,
      optimizer_stochastic_rounding:false});
    select(s,'adamw8bit_ringbuffer');assert.equal(s.optimizer_schedule_free,false);
  });
}
test('switch AdamW RingBuffer to Lion retains supported modes and drops Schedule-Free',()=>{
  const s=select(state(),'lion8bit_ringbuffer');
  assert.equal(s.optimizer_schedule_free,false);assert.equal(s.optimizer_cautious,true);
  assert.equal(s.optimizer_use_radam,false);assert.equal(s.optimizer_state_host_resident,true);
});
test('AdamW RingBuffer selection preserves saved settings',()=>{
  const s=state();assert.deepEqual(select(s,'adamw8bit_ringbuffer'),state());
});
for(const flag of ['optimizer_cautious','optimizer_schedule_free']) {
  test(`enabling ${flag} replaces its incompatible mode`,()=>{
    const s=state();s[flag]=true;for(const key of disabledOptimizerFlags(flag,true))s[key]=false;
    assert.equal(s[flag],true);assert.equal(s[flag==='optimizer_cautious'?'optimizer_schedule_free':'optimizer_cautious'],false);
    assert.equal(s.optimizer_state_host_resident,true);
  });
}
test('real form wires selection reset, exclusive toggles and Lion refusal',()=>{
  const form=fs.readFileSync(path.join(root,'TrainingConfig.tsx'),'utf8');
  assert.match(form,/for \(const key of unsupportedOptimizerFlags\(optimizer\)\) updateParam\(key, false\)/);
  for(const key of ['optimizer_cautious','optimizer_schedule_free'])
    assert.ok(form.includes(`for (const key of disabledOptimizerFlags("${key}", e.target.checked)) updateParam(key, false)`));
  const control=form.slice(form.indexOf('id="optimizer-schedule-free"'),form.indexOf('id="optimizer-schedule-free"')+300);
  assert.ok(control.includes('disabled={optimizer !== "adamw8bit_ringbuffer"}'));
});

test('disabling Schedule-Free or choosing Cautious clears hidden RAdam',()=>{
  for(const [flag,enabled] of [['optimizer_schedule_free',false],['optimizer_cautious',true]]) {
    const s=state();s[flag]=enabled;
    for(const key of disabledOptimizerFlags(flag,enabled))s[key]=false;
    assert.equal(s.optimizer_use_radam,false);assert.equal(s.optimizer_schedule_free,false);
  }
});
