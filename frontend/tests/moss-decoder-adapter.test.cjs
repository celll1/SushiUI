const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
function helpers(api) {
  const source = fs.readFileSync(path.join(__dirname, '../src/utils/api.ts'), 'utf8');
  const start = source.indexOf('export interface MossDecoderAdapterRebindRequest');
  assert.ok(start > 0);
  const result = ts.transpileModule(source.slice(start), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }, reportDiagnostics: true });
  assert.equal((result.diagnostics || []).filter(x => x.category === ts.DiagnosticCategory.Error).length, 0);
  const context = vm.createContext({ api, exports: {}, encodeURIComponent });
  vm.runInContext(result.outputText, context);
  return context.exports;
}
test('adapter conversion transports all paths and returns the observed global job', async () => {
  const calls = []; const job = { state: 'queued', job_id: 'one' };
  const api = { post: async (...args) => { calls.push(args); return { data: job }; } };
  const request = { source_path: 'source', target_path: 'target', adapter_path: 'adapter', output_directory: 'new' };
  assert.equal(await helpers(api).startMossDecoderAdapterRebind(request), job);
  assert.deepEqual(calls, [['/models/moss-image/vae-decoder/rebind-adapter', request]]);
});
test('status supports cancellation and DELETE binds the observed job identity', async () => {
  const calls = []; const job = { state: 'cancelling' }; const signal = new AbortController().signal;
  const h = helpers({ get: async (...a) => { calls.push(a); return { data: job }; }, delete: async (...a) => { calls.push(a); return { data: job }; } });
  assert.equal(await h.getMossDecoderAdapterRebindStatus(signal), job);
  assert.equal(calls[0][0], '/models/moss-image/vae-decoder/rebind-adapter');
  assert.equal(calls[0][1].signal, signal);
  assert.equal(await h.cancelMossDecoderAdapterRebind('a/b ?'), job);
  assert.equal(calls[1][0], '/models/moss-image/vae-decoder/rebind-adapter/a%2Fb%20%3F');
});
test('conversion helpers propagate errors without fabricating completion', async () => {
  const error = new Error('offline'); const fail = async () => { throw error; };
  const h = helpers({ get: fail, post: fail, delete: fail });
  for (const action of [() => h.getMossDecoderAdapterRebindStatus(), () => h.startMossDecoderAdapterRebind({}), () => h.cancelMossDecoderAdapterRebind('one')]) {
    await assert.rejects(action, e => e === error);
  }
});
