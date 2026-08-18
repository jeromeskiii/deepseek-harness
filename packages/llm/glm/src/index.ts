/**
 * Register a {@link GlmAdapter} for the `z-ai` provider route on `ctx.llm`,
 * with connection facts resolved per request instead of frozen at load: the
 * plugin layers its `cordis.yml` entry config under the optional `llm-glm`
 * user-settings section (`ctx.settings`) and resolves the API key through
 * the optional credential seam (`ctx.credentials`), so a changed base URL,
 * catalog, or key reaches the very next request without restarting anything,
 * while an in-flight stream keeps the facts it started with. The one
 * registration-captured fact — the retry policy — re-registers the route
 * in place when it changes.
 *
 * @module @deepseek-ai/dsh-llm-glm
 */

import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import { assertUsableApiKey, LlmError, resolveRetryPolicy, RetryPolicySchema } from '@deepseek-ai/dsh-llm'
import type { RetryPolicyConfig } from '@deepseek-ai/dsh-llm'
import { credentialRef } from '@deepseek-ai/dsh-credentials'
import { launchEnvironmentOf, type LaunchEnvironmentSnapshot } from '@deepseek-ai/dsh-launch-environment'
import { deepEqualJson, installSettingsSection, settingsNamespace } from '@deepseek-ai/dsh-settings'
import { MAX_TIMER_DELAY_MS } from '@deepseek-ai/dsh-timeout'
import { DEFAULT_CONTEXT_WINDOW, DEFAULT_GLM_CATALOG, DEFAULT_MAX_TOKENS, DEFAULT_STREAM_IDLE_TIMEOUT_MS, GLM_PROVIDER, GlmAdapter } from './adapter.ts'
import type { GlmCatalogModel, GlmConnectionOptions } from './adapter.ts'
import { DEFAULT_GLM_MODEL_ID } from './models.ts'

export {
  DEFAULT_CONTEXT_WINDOW,
  DEFAULT_GLM_CATALOG,
  DEFAULT_GLM_MODEL_ID,
  DEFAULT_MAX_TOKENS,
  DEFAULT_STREAM_IDLE_TIMEOUT_MS,
  GlmAdapter,
} from './adapter.ts'
export type { GlmAdapterOptions, GlmCatalogModel, GlmConnectionOptions } from './adapter.ts'
export type { RequestDefaults } from './serialize.ts'
export type { GlmWireChunk as WireChunk, GlmWireError as WireError, GlmWireMessage as WireMessage, GlmWireRequest as WireRequest, GlmWireUsage as WireUsage } from './types.ts'
export type * from './types.ts'
export type * from './models.ts'
export { supportsReasoningEffort } from './models.ts'

export const name = 'llm-glm'
export const inject = ['llm']

const NS = settingsNamespace('llm-glm')
const DEFAULT_API_KEY_ENV = 'ZAI_API_KEY'
/** Public API endpoint documented at https://docs.z.ai/api-reference/llm/chat-completion. */
export const PUBLIC_BASE_URL = 'https://api.z.ai/api/paas/v4'
/** Environment variable honored only from trusted launch-environment layers. */
const BASE_URL_ENV = 'ZAI_BASE_URL'

/**
 * Plugin config, validated by the same-named schemastery schema and doubling
 * as the `llm-glm` settings-section shape. Every field is optional in yml:
 * a missing API key resolves through {@link Config.apiKeyEnv} at each
 * request (a request without any key fails with `MISSING_CREDENTIAL`, not at
 * plugin load), omitted thinking mode falls through to provider default,
 * omitted reasoning effort follows the catalog (5.2 defaults to `max`,
 * earlier models drop the scalar entirely).
 */
export interface Config {
  /** Credential reference (environment-variable name) resolved per request; defaults to `ZAI_API_KEY`. */
  apiKeyEnv?: string
  /** Endpoint base; falls back to $ZAI_BASE_URL from a trusted environment layer, then the public API. */
  baseURL?: string
  /** Deployment thinking policy; `disabled` limits every conversation request to `off`. */
  thinking?: 'enabled' | 'disabled'
  /** Default thinking effort; honored only on GLM-5.2-and-newer per the catalog gate. */
  reasoningEffort?: 'max' | 'high'
  /** Default model for new sessions when none is configured (defaults to `glm-5.2`). */
  defaultModel?: string
  /** Default per-request output cap (default 32,768); a model's own cap and explicit request values win. */
  maxTokens?: number
  /** Positive context capacity used when the selected model has no exact value (default 1,048,576). */
  defaultContextWindow?: number
  /** Advisory models shown by discovery consumers; defaults to the curated GLM-5.2..GLM-4.5 catalog. */
  models?: GlmCatalogModel[]
  /** Maximum provider idle time while one stream read is outstanding (default five minutes). */
  streamIdleTimeoutMs?: number
  /** Provider-owned model-request retry policy; omission uses normal defaults. */
  retryPolicy?: RetryPolicyConfig
}

const catalogModel: z<GlmCatalogModel> = z.object({
  id: z.string().required(),
  name: z.string(),
  description: z.string(),
  contextWindow: z.number().step(1).min(1),
  maxTokens: z.number().step(1).min(1),
  inputModalities: z.array(z.union(['text', 'image'])).required(),
  supportsReasoningEffort: z.boolean(),
  webSearch: z.boolean(),
})

export const Config: z<Config> = z.object({
  apiKeyEnv: z.string().role('credential-ref').default(DEFAULT_API_KEY_ENV),
  baseURL: z.string(),
  thinking: z.union(['enabled', 'disabled']),
  reasoningEffort: z.union(['max', 'high']),
  defaultModel: z.string().default(DEFAULT_GLM_MODEL_ID),
  maxTokens: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULT_MAX_TOKENS),
  defaultContextWindow: z.number().step(1).min(1).default(DEFAULT_CONTEXT_WINDOW),
  models: z.array(catalogModel).default([...DEFAULT_GLM_CATALOG]),
  streamIdleTimeoutMs: z.number().min(Number.MIN_VALUE).max(MAX_TIMER_DELAY_MS).default(DEFAULT_STREAM_IDLE_TIMEOUT_MS),
  retryPolicy: RetryPolicySchema,
})

/** One resolution's complete request facts. Connection and credential facts are one value on purpose. */
export type ResolvedGlmOptions = GlmConnectionOptions

/** Resolve, validate, and detach the advisory model catalog. */
function resolveModels(models: readonly GlmCatalogModel[] | undefined): GlmCatalogModel[] {
  const seen = new Set<string>()
  return (models ?? DEFAULT_GLM_CATALOG).map((model) => {
    if (model.id.length === 0) throw new Error('llm-glm: catalog model ids must be non-empty')
    if (model.name !== undefined && model.name.length === 0) {
      throw new Error(`llm-glm: catalog model "${model.id}" has an empty name`)
    }
    if (!Number.isInteger(model.contextWindow) || model.contextWindow <= 0) {
      throw new Error(`llm-glm: catalog model "${model.id}" contextWindow must be a positive integer`)
    }
    if (!Number.isInteger(model.maxTokens) || model.maxTokens <= 0) {
      throw new Error(`llm-glm: catalog model "${model.id}" maxTokens must be a positive integer`)
    }
    if (model.inputModalities.length === 0) {
      throw new Error(`llm-glm: catalog model "${model.id}" must declare at least one input modality`)
    }
    if (seen.has(model.id)) throw new Error(`llm-glm: duplicate catalog model "${model.id}"`)
    seen.add(model.id)
    return {
      id: model.id,
      ...model.name === undefined ? {} : { name: model.name },
      ...model.description === undefined ? {} : { description: model.description },
      contextWindow: model.contextWindow,
      maxTokens: model.maxTokens,
      inputModalities: [...model.inputModalities],
      supportsReasoningEffort: model.supportsReasoningEffort,
      webSearch: model.webSearch,
    }
  })
}

/**
 * The one explicit resolve step from raw config to validated connection
 * facts. Programmatic construction may bypass Schemastery normalization, so
 * every default and bound is rejudged here.
 * @param config - raw plugin config or resolved settings snapshot.
 * @param environment - this run's environment layers, or `undefined` outside the product CLI.
 * @returns validated connection facts plus the credential reference.
 */
export function resolveAdapterOptions(config: Config, environment?: LaunchEnvironmentSnapshot): ResolvedGlmOptions {
  if (config.thinking === 'disabled'
    && config.reasoningEffort !== undefined) {
    throw new Error('llm-glm: reasoningEffort cannot be configured when thinking is disabled')
  }
  if (config.defaultContextWindow !== undefined
    && (!Number.isInteger(config.defaultContextWindow) || config.defaultContextWindow <= 0)) {
    throw new Error('llm-glm: defaultContextWindow must be a positive integer')
  }
  if (config.maxTokens !== undefined && (!Number.isSafeInteger(config.maxTokens) || config.maxTokens <= 0)) {
    throw new Error('llm-glm: maxTokens must be a positive safe integer')
  }
  if (config.defaultModel !== undefined && config.defaultModel.length === 0) {
    throw new Error('llm-glm: defaultModel must be a non-empty string')
  }
  const streamIdleTimeoutMs = config.streamIdleTimeoutMs ?? DEFAULT_STREAM_IDLE_TIMEOUT_MS
  if (!Number.isFinite(streamIdleTimeoutMs)
    || streamIdleTimeoutMs <= 0
    || streamIdleTimeoutMs > MAX_TIMER_DELAY_MS) {
    throw new Error(
      `llm-glm: streamIdleTimeoutMs must be a positive finite number no greater than ${MAX_TIMER_DELAY_MS}`,
    )
  }
  return {
    apiKeyEnv: credentialRef(config.apiKeyEnv ?? DEFAULT_API_KEY_ENV),
    baseURL: config.baseURL
      ?? environment?.get(BASE_URL_ENV)?.value
      ?? PUBLIC_BASE_URL,
    defaults: {
      thinking: config.thinking,
      reasoningEffort: config.reasoningEffort,
      defaultModel: config.defaultModel ?? DEFAULT_GLM_MODEL_ID,
    },
    maxTokens: config.maxTokens ?? DEFAULT_MAX_TOKENS,
    defaultContextWindow: config.defaultContextWindow ?? DEFAULT_CONTEXT_WINDOW,
    models: resolveModels(config.models),
    streamIdleTimeoutMs,
    retryPolicy: resolveRetryPolicy(config.retryPolicy, 'llm-glm: retryPolicy'),
  }
}

export function apply(ctx: Context, config: Config): void {
  let current: () => Config = () => config
  let lastRaw: Config | undefined
  let lastGood: ResolvedGlmOptions | undefined
  const options = (): ResolvedGlmOptions => {
    const raw = current()
    if (raw === lastRaw && lastGood !== undefined) return lastGood
    try {
      const next = resolveAdapterOptions(raw, launchEnvironmentOf(ctx))
      lastRaw = raw
      lastGood = next
      return next
    } catch (error) {
      // Static composition resolves before anything registers, so this branch
      // only sees a live settings snapshot failing a beyond-schema bound:
      // keep serving the last good facts and say so once per bad snapshot.
      if (lastGood === undefined) throw error
      lastRaw = raw
      ctx.logger.error('llm-glm: keeping the last good configuration after an invalid settings section')
      ctx.logger.error(error)
      return lastGood
    }
  }
  options()

  const resolveApiKey = async (connection: ResolvedGlmOptions): Promise<string> => {
    const ref = connection.apiKeyEnv
    const credentials = ctx.get('credentials')
    if (credentials !== undefined) {
      const hit = await credentials.resolve(ref)
      if (hit !== undefined) return assertUsableApiKey(hit.value, 'llm-glm', ref)
    } else {
      const ambient = launchEnvironmentOf(ctx).get(ref)
      if (ambient !== undefined && ambient.value.length > 0) {
        return assertUsableApiKey(ambient.value, 'llm-glm', ref)
      }
    }
    throw new LlmError(
      `llm-glm: no API key for provider route "${GLM_PROVIDER}"; store ${ref} through the credentials`
      + ` service (the web Models page writes it), or export ${ref} in the launching environment`,
      'MISSING_CREDENTIAL',
    )
  }

  const adapter = new GlmAdapter({ options, resolveApiKey })
  ctx.llm.registerConfigurableProviders([
    { provider: GLM_PROVIDER, displayName: 'Z.AI (GLM)', settingsNs: NS, settingsPath: [] },
  ])
  // Route effects bind to this apply fiber via the stable `ctx` reference,
  // even when a swap runs inside the scoped settings callback below.
  const registration = ctx.llm.registerAdapter([GLM_PROVIDER], adapter)
  let registeredPolicy = options().retryPolicy
  const ensureRegistrationFacts = (): void => {
    const policy = options().retryPolicy
    if (deepEqualJson(policy, registeredPolicy)) return
    // The registry captures the retry policy at registration, so it is the
    // one fact per-request resolution cannot refresh. `replace` re-reads it
    // in one synchronous registry section: disposing and re-registering
    // instead would publish an empty route set between the two, and an
    // observer that reacted to it would see this provider disappear and
    // come back.
    registration.replace([GLM_PROVIDER])
    registeredPolicy = policy
  }

  installSettingsSection(ctx, NS, Config, config, {
    setSource: (source) => {
      current = source
    },
    onChange: ensureRegistrationFacts,
  })
}
