const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const ts=require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH || '../node_modules/typescript');
const file=path.resolve(__dirname,'../src/components/common/QuantizedExportSection.tsx');
const source=ts.createSourceFile(file,fs.readFileSync(file,'utf8'),ts.ScriptTarget.Latest,true,ts.ScriptKind.TSX);
assert.equal(source.parseDiagnostics.length,0);
function expression(name){let value;function visit(node){if(ts.isVariableDeclaration(node)&&node.name.getText(source)===name)value=node.initializer.getText(source);ts.forEachChild(node,visit);}visit(source);assert.ok(value);return value;}
function evaluate(name,scope){return vm.runInNewContext(ts.transpileModule('('+expression(name)+')',{compilerOptions:{target:ts.ScriptTarget.ES2020}}).outputText,scope);}
for(const arch of ['iris_3b','ming_image_01','flux2'])test(arch+' export callback honors the destination contract',async()=>{
 const requests=[],events=[];const nativePackage=arch==='ming_image_01',irisNative=arch==='iris_3b';
 const scope={nativePackage,irisNative,modelIdentityRef:{current:'loaded'},path:'/new/model.safetensors',linkSiblings:true,overwrite:true,
 setError:v=>events.push(['error',v]),setStarting:v=>events.push(['starting',v]),startQuantizedExport:async v=>requests.push(v),refresh:async()=>events.push(['refresh'])};
 await evaluate('handleExport',scope)();
 assert.equal(requests[0].link_siblings,arch==='flux2');assert.equal(requests[0].overwrite,arch==='flux2');
 assert.deepEqual(events,[['error',null],['starting',true],['refresh'],['starting',false]]);
});
test('E5M2 inventory contributes to the displayed export count',()=>{
 assert.equal(evaluate('quantized',{inv:{int8:0,e4m3:0,e5m2:4}}),4);
 assert.equal(evaluate('quantized',{inv:{int8:2,e4m3:3}}),5);
});
test('export error preserves the API reason and stale errors are ignored',async()=>{
 for(const changed of [false,true]){
 const events=[],identity={current:'loaded'};
 const scope={nativePackage:false,irisNative:true,modelIdentityRef:identity,path:'/new/model.safetensors',linkSiblings:true,overwrite:true,
 setError:v=>events.push(['error',v]),setStarting:v=>events.push(['starting',v]),refresh:async()=>{},
 startQuantizedExport:async()=>{if(changed)identity.current='reloaded';throw {response:{data:{detail:'training is active'}}};}};
 await evaluate('handleExport',scope)();
 assert.deepEqual(events,changed?[['error',null],['starting',true]]:[['error',null],['starting',true],['error','training is active'],['starting',false]]);
 }
});
