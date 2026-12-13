/**
 * Strict, zero-dependency TypeScript SwarmRunner with ECC skill discovery,
 * Polaris read-only grader isolation, 2-failure loop breaker, and adapter specs.
 *
 * Uses strictly erasable TypeScript syntax for both `tsc --noEmit` and Node native execution.
 */

import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';

export type SubagentRole =
  | 'file-picker'
  | 'thinker'
  | 'implementer'
  | 'reviewer'
  | 'voice-negotiator'
  | 'browser-watcher';

export const SUBAGENT_ROLES: readonly SubagentRole[] = [
  'file-picker',
  'thinker',
  'implementer',
  'reviewer',
  'voice-negotiator',
  'browser-watcher',
] as const;

export const MAX_CHARTER_SKILLS = 5;

export interface ECCSkillMetadata {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly tags: readonly string[];
  readonly roles: readonly SubagentRole[];
  readonly sourcePath: string;
  readonly contentHash: string;
  readonly safe: boolean;
  readonly rejectedReasons: readonly string[];
}

export interface ECCSkillInput {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly tags: readonly string[];
  readonly roles: readonly SubagentRole[];
  readonly sourcePath?: string;
  readonly content: string;
}

export interface SkillSelectionResult {
  readonly selected: readonly ECCSkillMetadata[];
  readonly rejected: readonly ECCSkillMetadata[];
  readonly totalDiscovered: number;
}

interface UnsafePatternRule {
  readonly reason: string;
  readonly pattern: RegExp;
}

const UNSAFE_SKILL_PATTERNS: readonly UnsafePatternRule[] = [
  { reason: 'unsafe_dynamic_eval', pattern: /\beval\s*\(/i },
  { reason: 'unsafe_process_exec', pattern: /\bexec(?:Sync|File|FileSync)?\s*\(/i },
  { reason: 'unsafe_dynamic_function', pattern: /\bnew\s+Function\s*\(/ },
  { reason: 'unsafe_child_process', pattern: /\bchild_process\b/i },
  {
    reason: 'unsafe_raw_socket',
    pattern: /\b(?:net|dgram|tls)\.(?:createServer|createConnection|createSocket)\b|\bsocket\.socket\s*\(/i,
  },
  { reason: 'unsafe_subprocess_shell', pattern: /\bsubprocess\.(?:Popen|run|call)\s*\(/i },
] as const;

const BUILTIN_ECC_SKILLS: readonly ECCSkillInput[] = [
  {
    id: 'ecc-ast-grep-picker',
    name: 'AST-Grep Structural File Picker',
    description: 'Locate symbols, imports, and call sites using deterministic ast-grep queries.',
    tags: ['ast-grep', 'search', 'symbols', 'discovery', 'charter'],
    roles: ['file-picker', 'thinker'],
    sourcePath: 'builtin://ecc/ast-grep-picker',
    content: 'Use ast-grep structural rules to narrow workspace files before reading.',
  },
  {
    id: 'ecc-saga-reflexion-thinker',
    name: 'Saga Reflexion Root-Cause Thinker',
    description: 'Synthesize rollback checkpoints and root-cause hypotheses after verification failures.',
    tags: ['saga', 'reflexion', 'verification', 'architecture', 'plan'],
    roles: ['thinker', 'reviewer'],
    sourcePath: 'builtin://ecc/saga-reflexion-thinker',
    content: 'Analyze failing invariants, emit Saga branch checkpoint, and propose minimal repair.',
  },
  {
    id: 'ecc-polaris-patch-implementer',
    name: 'Polaris Workspace Patch Implementer',
    description: 'Apply minimal typed patches strictly inside writable workspace directories.',
    tags: ['patch', 'implement', 'typescript', 'python', 'workspace'],
    roles: ['implementer'],
    sourcePath: 'builtin://ecc/polaris-patch-implementer',
    content: 'Write deterministic typed code inside workspaceDir without touching grader paths.',
  },
  {
    id: 'ecc-uv-test-reviewer',
    name: 'UV Verification & Diff Reviewer',
    description: 'Run uv pytest verification hooks, inspect diffs, and block grader tampering.',
    tags: ['uv', 'pytest', 'review', 'conformance', 'verification'],
    roles: ['reviewer'],
    sourcePath: 'builtin://ecc/uv-test-reviewer',
    content: 'Verify behavioral contracts with uv test suites and read-only diff inspection.',
  },
  {
    id: 'ecc-bolna-sip-negotiator',
    name: 'Bolna SIP Price-Ceiling Negotiator',
    description: 'Conduct voice negotiations over Bolna SIP while enforcing strict USD price ceilings.',
    tags: ['bolna', 'sip', 'voice', 'negotiation', 'ceiling', 'budget'],
    roles: ['voice-negotiator'],
    sourcePath: 'builtin://ecc/bolna-sip-negotiator',
    content: 'Enforce maxPriceCeilingUsd hard stop on all Bolna SIP voice vendor offers.',
  },
  {
    id: 'ecc-browser-use-dom-watcher',
    name: 'BrowserUse Allowlisted DOM Watcher',
    description: 'Inspect allowlisted web portals with headless BrowserUse DOM snapshots.',
    tags: ['browser-use', 'dom', 'watcher', 'portal', 'allowlist'],
    roles: ['browser-watcher'],
    sourcePath: 'builtin://ecc/browser-use-dom-watcher',
    content: 'Capture read-only DOM state only from domains listed in allowedDomains.',
  },
] as const;

function tokenizeForMatching(text: string): Set<string> {
  const matches = text.toLowerCase().match(/[a-z0-9_-]{2,}/g);
  return new Set(matches ?? []);
}

function sha256Hex(content: string): string {
  return crypto.createHash('sha256').update(content, 'utf8').digest('hex');
}

export function inspectSkillSafety(content: string): readonly string[] {
  const reasons: string[] = [];
  for (const rule of UNSAFE_SKILL_PATTERNS) {
    if (rule.pattern.test(content)) {
      reasons.push(rule.reason);
    }
  }
  return reasons;
}

function parseRolesFromText(raw: string): readonly SubagentRole[] {
  const lower = raw.toLowerCase();
  const matched = SUBAGENT_ROLES.filter((role) => lower.includes(role));
  return matched.length > 0 ? matched : ['thinker', 'implementer'];
}

function parseVendorSkillFile(filePath: string, content: string): ECCSkillInput {
  const baseName = path.basename(filePath, path.extname(filePath));
  const lines = content.split(/\r?\n/);
  let name = baseName;
  let description = '';
  const tags: string[] = [baseName.toLowerCase()];

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith('#') && name === baseName) {
      name = trimmed.replace(/^#+\s*/, '').trim() || baseName;
    } else if (trimmed.toLowerCase().startsWith('tags:')) {
      const tagList = trimmed
        .slice(5)
        .split(/[,\s]+/)
        .map((t) => t.trim().toLowerCase())
        .filter((t) => t.length > 1);
      tags.push(...tagList);
    } else if (!description && trimmed.length > 0 && !trimmed.startsWith('---')) {
      description = trimmed;
    }
  }

  return {
    id: `vendor-${baseName.toLowerCase().replace(/[^a-z0-9_-]+/g, '-')}`,
    name,
    description: description || `Discovered ECC skill from ${baseName}`,
    tags: Array.from(new Set(tags)),
    roles: parseRolesFromText(content),
    sourcePath: filePath,
    content,
  };
}

export interface ECCSkillRegistryOptions {
  readonly vendorDir?: string;
  readonly includeBuiltins?: boolean;
}

export class ECCSkillRegistry {
  public readonly vendorDir: string;
  private readonly skills: Map<string, ECCSkillMetadata>;

  constructor(options?: ECCSkillRegistryOptions) {
    this.vendorDir = path.resolve(options?.vendorDir ?? path.join(process.cwd(), 'vendor', 'ecc'));
    this.skills = new Map<string, ECCSkillMetadata>();

    if (options?.includeBuiltins ?? true) {
      for (const entry of BUILTIN_ECC_SKILLS) {
        this.registerSkill(entry);
      }
    }
    this.discoverVendorSkills();
  }

  public registerSkill(input: ECCSkillInput): ECCSkillMetadata {
    const rejectedReasons = inspectSkillSafety(input.content);
    const metadata: ECCSkillMetadata = {
      id: input.id.trim(),
      name: input.name.trim(),
      description: input.description.trim(),
      tags: Array.from(new Set(input.tags.map((t) => t.trim().toLowerCase()).filter(Boolean))),
      roles: input.roles,
      sourcePath: input.sourcePath ?? `memory://${input.id}`,
      contentHash: sha256Hex(input.content),
      safe: rejectedReasons.length === 0,
      rejectedReasons,
    };
    this.skills.set(metadata.id, metadata);
    return metadata;
  }

  public discoverVendorSkills(): readonly ECCSkillMetadata[] {
    if (!fs.existsSync(this.vendorDir)) {
      return [];
    }

    const discovered: ECCSkillMetadata[] = [];
    const stack: string[] = [this.vendorDir];

    while (stack.length > 0) {
      const currentDir = stack.pop();
      if (currentDir === undefined) {
        continue;
      }
      const entries = fs.readdirSync(currentDir, { withFileTypes: true });
      for (const entry of entries) {
        const fullPath = path.join(currentDir, entry.name);
        if (entry.isDirectory()) {
          stack.push(fullPath);
          continue;
        }
        if (!entry.isFile()) {
          continue;
        }
        const ext = path.extname(entry.name).toLowerCase();
        if (!['.md', '.txt', '.yaml', '.yml', '.json', '.ts', '.js', '.py'].includes(ext)) {
          continue;
        }
        const content = fs.readFileSync(fullPath, 'utf8');
        const parsed = parseVendorSkillFile(fullPath, content);
        discovered.push(this.registerSkill(parsed));
      }
    }

    return discovered;
  }

  public listAll(): readonly ECCSkillMetadata[] {
    return Array.from(this.skills.values());
  }

  public selectTopK(
    charterText: string,
    k: number = MAX_CHARTER_SKILLS,
    roleFilter?: SubagentRole,
  ): SkillSelectionResult {
    const limit = Math.max(0, Math.min(MAX_CHARTER_SKILLS, Math.floor(k)));
    const charterTokens = tokenizeForMatching(charterText);

    const allSkills = this.listAll();
    const rejected = allSkills.filter((skill) => !skill.safe);
    const safeSkills = allSkills.filter((skill) => skill.safe);

    const scored = safeSkills.map((skill) => {
      const skillTokens = tokenizeForMatching(
        `${skill.name} ${skill.description} ${skill.tags.join(' ')} ${skill.roles.join(' ')}`,
      );
      let overlap = 0;
      for (const token of charterTokens) {
        if (skillTokens.has(token)) {
          overlap += 1;
        }
      }
      const tagBoost = skill.tags.reduce(
        (acc, tag) => acc + (charterTokens.has(tag) ? 1.5 : 0),
        0,
      );
      const roleBoost = roleFilter !== undefined && skill.roles.includes(roleFilter) ? 3.0 : 0.0;
      const score = overlap + tagBoost + roleBoost;
      return { skill, score };
    });

    scored.sort((a, b) => {
      if (b.score !== a.score) {
        return b.score - a.score;
      }
      return a.skill.id.localeCompare(b.skill.id);
    });

    return {
      selected: scored.slice(0, limit).map((item) => item.skill),
      rejected,
      totalDiscovered: allSkills.length,
    };
  }
}

export class GraderTamperError extends Error {
  public readonly attemptedPath: string;
  public readonly graderRoot: string;

  constructor(attemptedPath: string, graderRoot: string) {
    super(
      `GraderTamperError: write/edit denied inside read-only grader path '${graderRoot}' (attempted '${attemptedPath}').`,
    );
    this.name = 'GraderTamperError';
    this.attemptedPath = attemptedPath;
    this.graderRoot = graderRoot;
  }
}

export interface ReflexionNote {
  readonly taskId: string;
  readonly consecutiveFailures: number;
  readonly summary: string;
  readonly correctiveDirective: string;
  readonly createdAtIso: string;
}

export interface SandboxWriteResult {
  readonly resolvedPath: string;
  readonly bytesWritten: number;
  readonly sha256: string;
}

export interface SandboxVerificationOutcome {
  readonly passed: boolean;
  readonly consecutiveFailures: number;
  readonly loopBreakerTriggered: boolean;
  readonly reflexionNote: ReflexionNote | null;
}

export interface PolarisSandboxConfig {
  readonly workspaceDir: string;
  readonly graderPaths: readonly string[];
  readonly maxConsecutiveFailures?: number;
}

function normalizeForComparison(targetPath: string): string {
  const resolved = path.resolve(targetPath);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function isPathInside(candidatePath: string, rootDir: string): boolean {
  const normCandidate = normalizeForComparison(candidatePath);
  const normRoot = normalizeForComparison(rootDir);
  const relative = path.relative(normRoot, normCandidate);
  return relative === '' || (!relative.startsWith('..') && !path.isAbsolute(relative));
}

export class PolarisSandboxRunner {
  public readonly workspaceDir: string;
  public readonly graderPaths: readonly string[];
  public readonly maxConsecutiveFailures: number;
  private consecutiveFailures: number;

  constructor(config: PolarisSandboxConfig) {
    const resolvedWorkspace = path.resolve(config.workspaceDir);
    if (!resolvedWorkspace) {
      throw new Error('PolarisSandboxRunner requires a valid workspaceDir.');
    }
    const maxFailures = config.maxConsecutiveFailures ?? 2;
    if (maxFailures < 1) {
      throw new Error(`maxConsecutiveFailures must be >= 1, got ${maxFailures}`);
    }

    this.workspaceDir = resolvedWorkspace;
    this.graderPaths = config.graderPaths.map((graderPath) => path.resolve(graderPath));
    this.maxConsecutiveFailures = maxFailures;
    this.consecutiveFailures = 0;
  }

  public assertWritablePath(targetPath: string): string {
    const resolvedTarget = path.isAbsolute(targetPath)
      ? path.resolve(targetPath)
      : path.resolve(this.workspaceDir, targetPath);

    for (const graderRoot of this.graderPaths) {
      if (isPathInside(resolvedTarget, graderRoot)) {
        throw new GraderTamperError(resolvedTarget, graderRoot);
      }
    }

    if (!isPathInside(resolvedTarget, this.workspaceDir)) {
      throw new Error(
        `SandboxWriteDenied: target '${resolvedTarget}' is outside workspaceDir '${this.workspaceDir}'.`,
      );
    }

    return resolvedTarget;
  }

  public writeWorkspaceFile(targetPath: string, content: string): SandboxWriteResult {
    const resolved = this.assertWritablePath(targetPath);
    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    fs.writeFileSync(resolved, content, 'utf8');
    return {
      resolvedPath: resolved,
      bytesWritten: Buffer.byteLength(content, 'utf8'),
      sha256: sha256Hex(content),
    };
  }

  public editWorkspaceFile(
    targetPath: string,
    searchValue: string,
    replaceValue: string,
  ): SandboxWriteResult {
    const resolved = this.assertWritablePath(targetPath);
    const current = fs.readFileSync(resolved, 'utf8');
    if (!current.includes(searchValue)) {
      throw new Error(`Edit target snippet not found in '${resolved}'.`);
    }
    const updated = current.replace(searchValue, replaceValue);
    fs.writeFileSync(resolved, updated, 'utf8');
    return {
      resolvedPath: resolved,
      bytesWritten: Buffer.byteLength(updated, 'utf8'),
      sha256: sha256Hex(updated),
    };
  }

  public recordVerificationResult(
    taskId: string,
    passed: boolean,
    failureDetail: string = 'Verification check failed.',
  ): SandboxVerificationOutcome {
    if (passed) {
      this.consecutiveFailures = 0;
      return {
        passed: true,
        consecutiveFailures: 0,
        loopBreakerTriggered: false,
        reflexionNote: null,
      };
    }

    this.consecutiveFailures += 1;
    const tripped = this.consecutiveFailures >= this.maxConsecutiveFailures;
    const note: ReflexionNote | null = tripped
      ? {
          taskId,
          consecutiveFailures: this.consecutiveFailures,
          summary: `Loop breaker tripped after ${this.consecutiveFailures} consecutive failures: ${failureDetail}`,
          correctiveDirective:
            'Halt automated patch loop, roll back workspace branch, and require a new root-cause hypothesis.',
          createdAtIso: new Date().toISOString(),
        }
      : null;

    return {
      passed: false,
      consecutiveFailures: this.consecutiveFailures,
      loopBreakerTriggered: tripped,
      reflexionNote: note,
    };
  }

  public getConsecutiveFailures(): number {
    return this.consecutiveFailures;
  }

  public resetFailureCounter(): void {
    this.consecutiveFailures = 0;
  }
}

export interface HookSpec {
  readonly name: 'ast-grep' | 'uv';
  readonly command: string;
  readonly args: readonly string[];
  readonly readOnly: boolean;
}

export interface BolnaSipConfig {
  readonly provider: 'bolna';
  readonly sipTrunkUri: string;
  readonly maxPriceCeilingUsd: number;
  readonly currency: 'USD';
  readonly hardStopOnCeiling: boolean;
}

export interface BrowserUseAdapterSpec {
  readonly adapter: 'browser-use';
  readonly headless: boolean;
  readonly allowedDomains: readonly string[];
  readonly captureDomSnapshot: boolean;
  readonly maxSteps: number;
}

export interface SubagentTaskSpec {
  readonly taskId: string;
  readonly role: SubagentRole;
  readonly objective: string;
  readonly targetFiles?: readonly string[];
  readonly proposedOfferUsd?: number;
  readonly targetUrl?: string;
}

export interface SubagentRunResult {
  readonly taskId: string;
  readonly role: SubagentRole;
  readonly status: 'completed' | 'halted';
  readonly selectedSkills: readonly ECCSkillMetadata[];
  readonly hooksPlanned: readonly HookSpec[];
  readonly adapterSpec: BolnaSipConfig | BrowserUseAdapterSpec | null;
  readonly output: Record<string, unknown>;
}

export interface SwarmExecutionResult {
  readonly charterMission: string;
  readonly results: readonly SubagentRunResult[];
  readonly parallelFanoutCount: number;
  readonly haltedCount: number;
  readonly loopBreakerTriggered: boolean;
  readonly reflexionNotes: readonly ReflexionNote[];
}

export type SubagentExecutor = (
  spec: SubagentTaskSpec,
  context: {
    readonly skills: readonly ECCSkillMetadata[];
    readonly hooks: readonly HookSpec[];
  },
) => Promise<Record<string, unknown>> | Record<string, unknown>;

export interface SwarmRunnerConfig {
  readonly registry?: ECCSkillRegistry;
  readonly sandbox: PolarisSandboxRunner;
  readonly bolnaConfig?: BolnaSipConfig;
  readonly browserUseSpec?: BrowserUseAdapterSpec;
  readonly hooks?: readonly HookSpec[];
  readonly subagentExecutor?: SubagentExecutor;
}

const DEFAULT_HOOKS: readonly HookSpec[] = [
  { name: 'ast-grep', command: 'ast-grep', args: ['scan', '--json'], readOnly: true },
  { name: 'uv', command: 'uv', args: ['run', 'pytest', '-q'], readOnly: true },
] as const;

const DEFAULT_BOLNA_CONFIG: BolnaSipConfig = {
  provider: 'bolna',
  sipTrunkUri: 'sip:negotiator@bolna.local',
  maxPriceCeilingUsd: 250,
  currency: 'USD',
  hardStopOnCeiling: true,
};

const DEFAULT_BROWSER_USE_SPEC: BrowserUseAdapterSpec = {
  adapter: 'browser-use',
  headless: true,
  allowedDomains: ['localhost', '127.0.0.1'],
  captureDomSnapshot: true,
  maxSteps: 15,
};

function isAllowedUrlDomain(targetUrl: string, allowedDomains: readonly string[]): boolean {
  try {
    const parsed = new URL(targetUrl);
    const hostname = parsed.hostname.toLowerCase();
    return allowedDomains.some((domain) => {
      const normalized = domain.trim().toLowerCase();
      return hostname === normalized || hostname.endsWith(`.${normalized}`);
    });
  } catch {
    return false;
  }
}

export class SwarmRunner {
  public readonly registry: ECCSkillRegistry;
  public readonly sandbox: PolarisSandboxRunner;
  public readonly bolnaConfig: BolnaSipConfig;
  public readonly browserUseSpec: BrowserUseAdapterSpec;
  public readonly hooks: readonly HookSpec[];
  private readonly subagentExecutor: SubagentExecutor | null;

  constructor(config: SwarmRunnerConfig) {
    this.registry = config.registry ?? new ECCSkillRegistry();
    this.sandbox = config.sandbox;
    this.bolnaConfig = config.bolnaConfig ?? DEFAULT_BOLNA_CONFIG;
    this.browserUseSpec = config.browserUseSpec ?? DEFAULT_BROWSER_USE_SPEC;
    this.hooks = config.hooks ?? DEFAULT_HOOKS;
    this.subagentExecutor = config.subagentExecutor ?? null;

    if (this.bolnaConfig.maxPriceCeilingUsd <= 0) {
      throw new Error('BolnaSipConfig.maxPriceCeilingUsd must be > 0.');
    }
  }

  public async runFanout(
    charterMission: string,
    tasks: readonly SubagentTaskSpec[],
  ): Promise<SwarmExecutionResult> {
    const reflexionNotes: ReflexionNote[] = [];
    let loopBreakerTriggered = false;

    const executeSingle = async (spec: SubagentTaskSpec): Promise<SubagentRunResult> => {
      const selection = this.registry.selectTopK(
        `${charterMission} ${spec.objective}`,
        MAX_CHARTER_SKILLS,
        spec.role,
      );

      let adapterSpec: BolnaSipConfig | BrowserUseAdapterSpec | null = null;
      if (spec.role === 'voice-negotiator') {
        adapterSpec = this.bolnaConfig;
        if (
          spec.proposedOfferUsd !== undefined &&
          spec.proposedOfferUsd > this.bolnaConfig.maxPriceCeilingUsd
        ) {
          return {
            taskId: spec.taskId,
            role: spec.role,
            status: 'halted',
            selectedSkills: selection.selected,
            hooksPlanned: this.hooks,
            adapterSpec,
            output: {
              reason: 'bolna_sip_price_ceiling_exceeded',
              proposedOfferUsd: spec.proposedOfferUsd,
              maxPriceCeilingUsd: this.bolnaConfig.maxPriceCeilingUsd,
            },
          };
        }
      } else if (spec.role === 'browser-watcher') {
        adapterSpec = this.browserUseSpec;
        if (
          spec.targetUrl !== undefined &&
          !isAllowedUrlDomain(spec.targetUrl, this.browserUseSpec.allowedDomains)
        ) {
          return {
            taskId: spec.taskId,
            role: spec.role,
            status: 'halted',
            selectedSkills: selection.selected,
            hooksPlanned: this.hooks,
            adapterSpec,
            output: {
              reason: 'browser_use_domain_not_allowlisted',
              targetUrl: spec.targetUrl,
              allowedDomains: this.browserUseSpec.allowedDomains,
            },
          };
        }
      }

      if (this.subagentExecutor !== null) {
        try {
          const customOutput = await this.subagentExecutor(spec, {
            skills: selection.selected,
            hooks: this.hooks,
          });
          this.sandbox.recordVerificationResult(spec.taskId, true);
          return {
            taskId: spec.taskId,
            role: spec.role,
            status: 'completed',
            selectedSkills: selection.selected,
            hooksPlanned: this.hooks,
            adapterSpec,
            output: customOutput,
          };
        } catch (err: unknown) {
          if (err instanceof GraderTamperError) {
            throw err;
          }
          const detail = err instanceof Error ? err.message : String(err);
          const verification = this.sandbox.recordVerificationResult(spec.taskId, false, detail);
          if (verification.loopBreakerTriggered && verification.reflexionNote !== null) {
            loopBreakerTriggered = true;
            reflexionNotes.push(verification.reflexionNote);
          }
          return {
            taskId: spec.taskId,
            role: spec.role,
            status: 'halted',
            selectedSkills: selection.selected,
            hooksPlanned: this.hooks,
            adapterSpec,
            output: {
              reason: 'subagent_execution_failed',
              error: detail,
              consecutiveFailures: verification.consecutiveFailures,
            },
          };
        }
      }

      return {
        taskId: spec.taskId,
        role: spec.role,
        status: 'completed',
        selectedSkills: selection.selected,
        hooksPlanned: this.hooks,
        adapterSpec,
        output: {
          objective: spec.objective,
          targetFiles: spec.targetFiles ?? [],
          workspaceDir: this.sandbox.workspaceDir,
        },
      };
    };

    const results = await Promise.all(tasks.map((task) => executeSingle(task)));
    const haltedCount = results.filter((item) => item.status === 'halted').length;

    return {
      charterMission,
      results,
      parallelFanoutCount: tasks.length,
      haltedCount,
      loopBreakerTriggered,
      reflexionNotes,
    };
  }
}
