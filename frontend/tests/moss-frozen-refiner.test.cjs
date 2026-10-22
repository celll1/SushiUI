const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const text = fs.readFileSync(path.resolve(__dirname, '../src/components/training/TrainingConfig.tsx'), 'utf8');
const tree = ts.createSourceFile('TrainingConfig.tsx', text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const expressions = {};
let sanitize;
function walk(node) {
  if (ts.isVariableDeclaration(node) && ['mossRefinerChoice','mossFrozenRefiner','mossFrozenBlockSwapAllowed'].includes(node.name.getText(tree))) {
    expressions[node.name.getText(tree)] = node.initializer.getText(tree);
  }
  if (ts.isIfStatement(node) && node.expression.getText(tree).includes('mossFrozenBlockSwapAllowed')
      && node.thenStatement.getText(tree).includes('updateParam("block_swap_h2d_only", false)')) sanitize = node.getText(tree);
  ts.forEachChild(node, walk);
}
walk(tree);
assert.equal(Object.keys(expressions).length, 3);assert(sanitize);
function check(method, mode, attach, trainUnet, expected) {
  const writes=[];
  const context={trainingMethod:method,trainUnet,isMossImageModel:true,senseNovaBlockSwap:false,
    params:{latent_refiner:attach,latent_refiner_training_mode:mode,block_swap_h2d_only:true},trainingDefaults:{},
    updateParam:(...args)=>writes.push(args)};
  const program=Object.entries(expressions).map(([key,value])=>`const ${key}=${value};`).join('\n')
    + `result=mossFrozenBlockSwapAllowed;${sanitize}`;
  vm.runInNewContext(ts.transpileModule(program,{compilerOptions:{target:ts.ScriptTarget.ES2020}}).outputText,context);
  assert.equal(context.result,expected);
  assert.deepEqual(writes,expected?[]:[['block_swap_h2d_only',false]]);
}
for (const attach of ['attach','inherit']) test(`Full refiner_only ${attach} keeps H2D enabled`,()=>check('full_finetune','refiner_only',attach,true,true));
for (const mode of ['joint','base_only']) test(`Full ${mode} clears frozen H2D`,()=>check('full_finetune',mode,'attach',true,false));
for (const attach of ['off','detach']) test(`Full ${attach} clears frozen H2D`,()=>check('full_finetune','refiner_only',attach,true,false));
test('disabled DiT scope refuses frozen refiner path',()=>check('full_finetune','refiner_only','attach',false,false));
for (const method of ['lora','controlnet']) test(`${method} retains existing frozen swap`,()=>check(method,'joint','off',true,true));
test('ReLoRA still clears frozen H2D',()=>check('relora','refiner_only','attach',true,false));
test('H2D checkbox uses the same eligibility as state sanitation',()=>assert.match(text,/baseModelArch === "flux2".*\|\| mossFrozenBlockSwapAllowed/));

for (const method of ['lora','controlnet']) test(`${method} inherited frozen refiner retains H2D`,()=>check(method,'base_only','inherit',true,true));
test('ReLoRA frozen refiner still clears H2D',()=>check('relora','base_only','inherit',true,false));
