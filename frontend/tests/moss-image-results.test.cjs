const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require(process.env.SUSHIUI_TEST_TYPESCRIPT_PATH);
const source = fs.readFileSync(path.resolve(__dirname, '../src/utils/api.ts'), 'utf8');
const ast = ts.createSourceFile('api.ts', source, ts.ScriptTarget.Latest, true);
const declaration = ast.statements.find(node => ts.isVariableStatement(node) &&
  node.declarationList.declarations.some(item => item.name.getText(ast) === 'getImageResultFiles'));
assert.ok(declaration);
const compiled = ts.transpileModule(declaration.getText(ast), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2021 }
});
const moduleValue = { exports: {} };
vm.runInNewContext(compiled.outputText, { exports: moduleValue.exports, module: moduleValue });
const files = value => JSON.parse(JSON.stringify(moduleValue.exports.getImageResultFiles(value)));

test('MOSS gallery batches retain every ordered image', () => {
  const images = [{ filename: 'first.png', seed: 14 }, { filename: 'second.png', seed: 15 }];
  assert.deepEqual(files({ image: images[0], images }), images.map(image => ({ filename: image.filename, image })));
});
test('MOSS skip-gallery batches retain every filename for queue and studio', () => {
  assert.deepEqual(files({ filename: 'first.png', filenames: ['first.png', 'second.png'] }),
    [{ filename: 'first.png' }, { filename: 'second.png' }]);
});
test('single-image and empty legacy responses retain their behavior', () => {
  assert.deepEqual(files({ filename: 'one.png' }), [{ filename: 'one.png' }]);
  assert.deepEqual(files({}), []);
});
test('Ming frame ordering and roles still take precedence', () => {
  const result = { filenames: ['other.png'], groups: [{ group_id: 'g',
    filenames: ['aux.png', 'layer.png'], roles: ['auxiliary_canvas', 'layer_1'] }] };
  assert.deepEqual(files(result), [
    { filename: 'aux.png', groupId: 'g', role: 'auxiliary_canvas' },
    { filename: 'layer.png', groupId: 'g', role: 'layer_1' }
  ]);
});
