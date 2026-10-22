const fs = require('node:fs');
const path = require('node:path');
const { execFileSync, spawnSync } = require('node:child_process');

const frontend = path.resolve(__dirname, '..');
const repo = path.dirname(frontend);
const args = process.argv.slice(2);
if (args.some(arg => arg !== '--build')) {
  console.error('Usage: npm run verify [-- --build]');
  process.exit(2);
}

const dependencies = path.join(frontend, 'node_modules');
const tsc = path.join(dependencies, 'typescript', 'bin', 'tsc');
const next = path.join(dependencies, 'next', 'dist', 'bin', 'next');
if (!fs.existsSync(tsc) || (args.includes('--build') && !fs.existsSync(next))) {
  console.error('Installed frontend dependencies are required; no packages were installed.');
  process.exit(2);
}

const outputRoot = path.resolve(process.env.SUSHIUI_FRONTEND_VERIFY_OUTPUT_ROOT
  || path.join(repo, 'outputs', 'frontend-verification'));
fs.mkdirSync(outputRoot, { recursive: true });
const output = fs.mkdtempSync(path.join(outputRoot, 'check-'));
const project = path.join(output, 'frontend');
const report = {
  started: new Date().toISOString(),
  node: process.version,
  source: 'Current tracked and non-ignored frontend working files; generated next-env types if present',
  isolation: 'Separate project/output; installed dependencies linked without installation; two build workers',
  checks: [],
};
const saveReport = () => fs.writeFileSync(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
try {
  report.revision = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo, encoding: 'utf8' }).trim();
  report.workingTree = execFileSync('git', ['status', '--short', '--', 'frontend'], { cwd: repo, encoding: 'utf8' }).trim();
  report.typescript = require(path.join(dependencies, 'typescript', 'package.json')).version;
  if (args.includes('--build')) report.next = require(path.join(dependencies, 'next', 'package.json')).version;
  fs.mkdirSync(project);
  const files = execFileSync('git', ['ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', 'frontend'],
    { cwd: repo, encoding: 'utf8' }).split('\0').filter(Boolean);
  for (const file of new Set(files)) {
    const source = path.resolve(repo, file);
    const relative = path.relative(frontend, source);
    if (relative.startsWith('..') || path.isAbsolute(relative)) throw new Error(`Invalid frontend path: ${file}`);
    if (!fs.existsSync(source)) continue;
    const target = path.join(project, relative);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.copyFileSync(source, target);
  }
  const nextEnv = path.join(frontend, 'next-env.d.ts');
  if (fs.existsSync(nextEnv)) fs.copyFileSync(nextEnv, path.join(project, 'next-env.d.ts'));
  fs.symlinkSync(dependencies, path.join(project, 'node_modules'), process.platform === 'win32' ? 'junction' : 'dir');

  // Limit build workers without changing the application's checked-in config.
  if (args.includes('--build')) fs.appendFileSync(path.join(project, 'next.config.js'),
    '\nmodule.exports = { ...module.exports, experimental: { ...module.exports.experimental, cpus: 2 } };\n');
  saveReport();
} catch (error) {
  report.setupError = { code: error.code, message: error.message };
  saveReport();
  console.error(`Verification setup failed: ${error.message}\nReport: ${path.join(output, 'report.json')}`);
  process.exit(2);
}
function run(name, script, flags) {
  const log = path.join(output, `${name}.log`);
  const fd = fs.openSync(log, 'w');
  console.log(`${name}: running (log: ${log})`);
  const started = Date.now();
  let result;
  try {
    result = spawnSync(process.execPath, [script, ...flags], {
      cwd: project, env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1' }, stdio: ['ignore', fd, fd],
    });
  } finally {
    fs.closeSync(fd);
  }
  const text = fs.readFileSync(log, 'utf8');
  const check = {
    name, exitCode: result.status, signal: result.signal, elapsedMs: Date.now() - started,
    error: result.error?.message, log: path.basename(log),
    diagnostics: name === 'type-check' ? (text.match(/error TS\d+:/g) ?? []).length : undefined,
  };
  report.checks.push(check);
  saveReport();
  console.log(`${name}: ${result.status === 0 ? 'passed' : 'failed'}${check.diagnostics === undefined ? '' : ` (${check.diagnostics} diagnostics)`}`);
  if (result.error) console.error(result.error.message);
}

run('type-check', tsc, ['--noEmit', '--incremental', 'false', '--pretty', 'false']);
if (args.includes('--build')) run('build', next, ['build']);
console.log(`Report: ${path.join(output, 'report.json')}`);
process.exitCode = report.checks.every(check => check.exitCode === 0) ? 0 : 1;
