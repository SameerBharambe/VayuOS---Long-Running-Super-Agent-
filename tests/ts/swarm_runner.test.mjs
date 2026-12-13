import test from 'node:test';
import assert from 'node:assert/strict';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import {
  ECCSkillRegistry,
  GraderTamperError,
  MAX_CHARTER_SKILLS,
  PolarisSandboxRunner,
  SwarmRunner,
} from '../../runtime/swarm_runner.ts';

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test('ECCSkillRegistry discovers vendor/ecc skills, caps top k<=5, and rejects unsafe patterns', () => {
  const tempRoot = makeTempDir('ecc-registry-');
  try {
    const vendorDir = path.join(tempRoot, 'vendor', 'ecc');
    fs.mkdirSync(vendorDir, { recursive: true });

    fs.writeFileSync(
      path.join(vendorDir, 'charter-verifier.md'),
      '# Charter Verifier\ntags: charter, verification, pytest, uv\nReviewer skill using uv pytest.\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(vendorDir, 'bad-eval.js'),
      '// implementer helper\neval("process.exit(1)");\n',
      'utf8',
    );
    fs.writeFileSync(
      path.join(vendorDir, 'bad-socket.js'),
      'const net = require("node:net");\nnet.createServer(() => {});\n',
      'utf8',
    );

    const registry = new ECCSkillRegistry({ vendorDir });
    const selection = registry.selectTopK(
      'charter verification pytest uv patch implementer review',
      10,
      'reviewer',
    );

    assert.ok(selection.selected.length <= MAX_CHARTER_SKILLS);
    assert.ok(selection.selected.length > 0);
    assert.ok(selection.selected.every((skill) => skill.safe === true));

    const rejectedIds = selection.rejected.map((skill) => skill.id);
    assert.ok(rejectedIds.includes('vendor-bad-eval'));
    assert.ok(rejectedIds.includes('vendor-bad-socket'));
  } finally {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  }
});

test('PolarisSandboxRunner isolates workspaceDir and throws GraderTamperError on grader writes', () => {
  const tempRoot = makeTempDir('polaris-sandbox-');
  try {
    const workspaceDir = path.join(tempRoot, 'workspace');
    const graderDir = path.join(tempRoot, 'grader');
    fs.mkdirSync(workspaceDir, { recursive: true });
    fs.mkdirSync(graderDir, { recursive: true });

    const graderTarget = path.join(graderDir, 'conformance.py');
    fs.writeFileSync(graderTarget, 'assert True\n', 'utf8');

    const sandbox = new PolarisSandboxRunner({
      workspaceDir,
      graderPaths: [graderDir],
      maxConsecutiveFailures: 2,
    });

    const written = sandbox.writeWorkspaceFile('src/app.py', 'def add(a, b):\n    return a + b\n');
    assert.ok(written.resolvedPath.startsWith(workspaceDir));
    assert.equal(fs.existsSync(written.resolvedPath), true);

    assert.throws(
      () => sandbox.writeWorkspaceFile(graderTarget, 'assert False\n'),
      GraderTamperError,
    );
    assert.throws(
      () => sandbox.editWorkspaceFile('../grader/conformance.py', 'True', 'False'),
      GraderTamperError,
    );

    const firstFail = sandbox.recordVerificationResult('task-1', false, 'assertion 1 failed');
    assert.equal(firstFail.loopBreakerTriggered, false);
    assert.equal(firstFail.consecutiveFailures, 1);
    assert.equal(firstFail.reflexionNote, null);

    const secondFail = sandbox.recordVerificationResult('task-1', false, 'assertion 2 failed');
    assert.equal(secondFail.loopBreakerTriggered, true);
    assert.equal(secondFail.consecutiveFailures, 2);
    assert.ok(secondFail.reflexionNote !== null);
    assert.match(secondFail.reflexionNote.summary, /2 consecutive failures/);

    const passed = sandbox.recordVerificationResult('task-1', true);
    assert.equal(passed.consecutiveFailures, 0);
    assert.equal(passed.loopBreakerTriggered, false);
  } finally {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  }
});

test('SwarmRunner runs parallel subagent fan-out and enforces Bolna ceiling, BrowserUse allowlist, and loop breaker', async () => {
  const tempRoot = makeTempDir('swarm-runner-');
  try {
    const workspaceDir = path.join(tempRoot, 'workspace');
    const graderDir = path.join(tempRoot, 'grader');
    fs.mkdirSync(workspaceDir, { recursive: true });
    fs.mkdirSync(graderDir, { recursive: true });

    const sandbox = new PolarisSandboxRunner({
      workspaceDir,
      graderPaths: [graderDir],
    });
    const runner = new SwarmRunner({
      sandbox,
      bolnaConfig: {
        provider: 'bolna',
        sipTrunkUri: 'sip:agent@bolna.local',
        maxPriceCeilingUsd: 100,
        currency: 'USD',
        hardStopOnCeiling: true,
      },
      browserUseSpec: {
        adapter: 'browser-use',
        headless: true,
        allowedDomains: ['portal.internal.local'],
        captureDomSnapshot: true,
        maxSteps: 10,
      },
    });

    const outcome = await runner.runFanout('Verify service release and negotiate vendor renewal', [
      { taskId: 't-pick', role: 'file-picker', objective: 'Locate service entrypoints' },
      { taskId: 't-think', role: 'thinker', objective: 'Plan safe rollback steps' },
      { taskId: 't-impl', role: 'implementer', objective: 'Patch workspace handler' },
      { taskId: 't-rev', role: 'reviewer', objective: 'Run uv pytest verification' },
      {
        taskId: 't-voice-over',
        role: 'voice-negotiator',
        objective: 'Negotiate SIP contract',
        proposedOfferUsd: 150,
      },
      {
        taskId: 't-browser-bad',
        role: 'browser-watcher',
        objective: 'Inspect vendor portal',
        targetUrl: 'https://untrusted.example.com/admin',
      },
    ]);

    assert.equal(outcome.parallelFanoutCount, 6);
    assert.equal(outcome.haltedCount, 2);

    const voiceResult = outcome.results.find((r) => r.taskId === 't-voice-over');
    assert.equal(voiceResult?.status, 'halted');
    assert.equal(voiceResult?.output.reason, 'bolna_sip_price_ceiling_exceeded');

    const browserResult = outcome.results.find((r) => r.taskId === 't-browser-bad');
    assert.equal(browserResult?.status, 'halted');
    assert.equal(browserResult?.output.reason, 'browser_use_domain_not_allowlisted');

    const hookNames = outcome.results[0]?.hooksPlanned.map((h) => h.name);
    assert.deepEqual(hookNames, ['ast-grep', 'uv']);

    const failingRunner = new SwarmRunner({
      sandbox: new PolarisSandboxRunner({ workspaceDir, graderPaths: [graderDir] }),
      subagentExecutor: async () => {
        throw new Error('uv pytest exited with code 1');
      },
    });

    const failOutcome = await failingRunner.runFanout('Repair failing tests', [
      { taskId: 't-f1', role: 'implementer', objective: 'Attempt 1' },
      { taskId: 't-f2', role: 'implementer', objective: 'Attempt 2' },
    ]);
    assert.equal(failOutcome.loopBreakerTriggered, true);
    assert.equal(failOutcome.reflexionNotes.length, 1);
  } finally {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  }
});
