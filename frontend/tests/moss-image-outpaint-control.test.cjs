const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const form = fs.readFileSync(path.join(root,'src/components/generation/OutpaintPanel.tsx'),'utf8');
const api = fs.readFileSync(path.join(root,'src/utils/api.ts'),'utf8');

test('MOSS edge and crop modes explain compatible native artifacts',()=>{
  assert.ok(form.includes('edge extrapolation with a native RGB Control artifact'));
  assert.ok(form.includes('MOSS preserves the placed source pixels exactly'));
  assert.ok(form.includes('{ value: "edge_extrapolate"'));
  assert.ok(form.includes('{ value: "crop_mask"'));
});

test('Existing edge/pin options retain multipart and panel restoration paths',()=>{
  for(const key of ['outpaint_controlnet_detector','outpaint_controlnet_depth','outpaint_controlnet_taper',
      'outpaint_pin_corner_relax_radius_px','outpaint_pin_corner_relax_min']){
    assert.ok(api.includes('formData.append("'+key+'"'));
    assert.ok(form.includes('"'+key+'"'));
    assert.ok(form.includes('params.'+key));
  }
  const compiled=ts.transpileModule(form,{compilerOptions:{jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2021},reportDiagnostics:true});
  assert.deepEqual((compiled.diagnostics||[]).filter(item=>item.category===ts.DiagnosticCategory.Error),[]);
});
