/**
 * `GlmAdapter`: fetch + SSE against Z.AI's OpenAI-compatible
 * `chat/completions` endpoint, emitting harness StreamChunks. The adapter
 * is transport-only: connection facts arrive through a thunk resolved once
 * per operation and the bearer token through a per-request resolver, so
 * the registering plugin owns validation, layering, and credential policy.
 *
 * @module dsh-llm-glm/adapter
 */

import {
  attributionHeaders,
  CONTEXT_WINDOW_EXCEEDED_CODE,
  isContextWindowExceededError,
  isQuotaExceededError,
  LlmAdapter,
  LlmError,
  ProviderRequestId,
  QUOTA_EXCEEDED_CODE,
  ReasoningEffortId,
} from '@deepseek-ai/dsh-llm'
import type {
  GenerateOptions,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  ResolvedRetryPolicy,
  StreamChunk,
} from '@deepseek-ai/dsh-llm'
import type { CredentialRef } from '@deepseek-ai/dsh-credentials'
import { idleWatchdog, timeoutOf } from '@deepseek-ai/dsh-timeout'
import { catalogEntry, DEFAULT_GLM_MODEL_ID, GLM_CATALOG, supportsReasoningEffort } from './models.ts'
import type { GlmCatalogModel } from './models.ts'
import { parseSse } from './sse.ts'
import { assertModelAccepts, serializeRequest } from './serialize.ts'
import type { RequestDefaults } from './serialize.ts'
import { translate } from './translate.ts'
import type { WireError } from './types.ts'

/**
 * Validated connection facts for one operation. The plugin's `resolveAdapterOptions`
 * is the one explicit resolve step producing this shape; the adapter trusts it and
 * re-reads it per operation so a configuration change reaches the next request
 * without re-registration.
 */
export interface GlmConnectionOptions {
  /** Endpoint base; `/chat/completions` is appended. */
  baseURL: string
  /** Credential reference; resolved per request against the same generation's snapshot. */
  apiKeyEnv: CredentialRef
  /** Deployment thinking defaults (mode, effort, default-model). */
  defaults: RequestDefaults
  /** Default per-request output cap; explicit request values win. */
  maxTokens: number
  /** Positive context capacity used when the selected model has no exact value. */
  defaultContextWindow: number
  /** Advisory models exposed to discovery consumers; requests remain unrestricted. */
  models: readonly GlmCatalogModel[]
  /** Maximum provider idle time while one stream read is outstanding. */
  streamIdleTimeoutMs: number
  /** Provider-owned model-request retry policy, already resolved. */
  retryPolicy: ResolvedRetryPolicy
}

/** Constructor options for {@link GlmAdapter}: the operation-local resolution hooks the plugin owns. */
export interface GlmAdapterOptions {
  /** Current validated connection facts; called once per operation. */
  options: () => GlmConnectionOptions
  /**
   * Resolve the bearer token for the connection facts of one request. The
   * snapshot is passed in — never re-read — so the key can only ever come
   * from the same resolution as the endpoint it is sent to. Throws `LlmError`
   * `MISSING_CREDENTIAL` when no key is available anywhere.
   */
  resolveApiKey: (connection: GlmConnectionOptions) => Promise<string>
}

/** Default maximum idle interval while an adapter stream read is outstanding. */
export const DEFAULT_STREAM_IDLE_TIMEOUT_MS = 300_000
/** Default combined request/response context capacity. */
export const DEFAULT_CONTEXT_WINDOW = 1_048_576
/** Default per-request output-token cap. */
export const DEFAULT_MAX_TOKENS = 32_768

const STREAM_IDLE_TIMEOUT_CODE = 'LLM_STREAM_IDLE_TIMEOUT'

const OFF_REASONING_EFFORT = ReasoningEffortId('off')
const LOW_REASONING_EFFORT = ReasoningEffortId('low')
const MAX_REASONING_EFFORT = ReasoningEffortId('max')
/**
 * Selectable reasoning efforts for one model whose catalog entry accepts
 * `reasoning_effort` (GLM-5.2-and-newer). GLM-4.x ships only the binary
 * thinking toggle, so the efforts list collapses to `off` + a single `enabled`
 * marker that the call-consumer never selects directly; we expose `off`
 * alone as the conservative user-facing choice so defaults make sense.
 */
const EFFORTFUL_REASONING_EFFORTS = [
  { id: OFF_REASONING_EFFORT, name: 'Off' },
  { id: LOW_REASONING_EFFORT, name: 'Light' },
  { id: MAX_REASONING_EFFORT, name: 'Max' },
] as const
const BINARY_REASONING_EFFORTS = [
  { id: OFF_REASONING_EFFORT, name: 'Off' },
] as const

const DEFAULT_PROVIDER_NAME = 'Z.AI (GLM)'
const PROVIDER = 'z-ai'

function modelInfo(provider: string, model: GlmCatalogModel): LlmModelInfo {
  return {
    provider,
    id: model.id,
    name: model.name ?? model.id,
    ...model.description === undefined ? {} : { description: model.description },
    inputModalities: model.inputModalities,
  }
}

function providerRetryAfterMs(value: string | null): number | undefined {
  if (value === null) return undefined
  if (/^\d+$/.test(value)) {
    const delay = Number(value) * 1_000
    return Number.isFinite(delay) && delay > 0 ? delay : undefined
  }
  const delay = Date.parse(value) - Date.now()
  return Number.isFinite(delay) && delay > 0 ? delay : undefined
}

function requestId(headers: Headers): ReturnType<typeof ProviderRequestId> | undefined {
  const value = headers.get('x-request-id') ?? headers.get('x-zai-request-id')
  return value === null || value.length === 0 ? undefined : ProviderRequestId(value)
}

/**
 * Map an HTTP status to a stable LlmError code.
 * @param status - status of a non-2xx provider response.
 * @param error - parsed provider error body, when available.
 * @returns the normalized harness error code.
 */
export function httpErrorCode(status: number, error?: WireError['error']): string {
  if (status === 401 || status === 403) return 'AUTH'
  const detail = [error?.code, error?.type, error?.message].filter(Boolean).join(' ')
  if (isQuotaExceededError(detail)) return QUOTA_EXCEEDED_CODE
  if (status === 429) return 'RATE_LIMIT'
  if (status === 400) {
    if (isContextWindowExceededError(detail)) return CONTEXT_WINDOW_EXCEEDED_CODE
    return 'INVALID_REQUEST'
  }
  if (status >= 500) return 'SERVER'
  return `HTTP_${status}`
}

/**
 * The Z.AI/GLM chat-completions adapter. One instance serves every model id
 * it was registered under (the harness model id IS the wire model id).
 *
 * One stable signal reaches both initial fetch and body reads. Caller aborts
 * map to `ABORTED`; the configured per-read idle watchdog maps to `TIMEOUT`.
 */
export class GlmAdapter extends LlmAdapter {
  constructor(private readonly config: GlmAdapterOptions) {
    super()
  }

  override providerInfo(provider: string): LlmProviderInfo {
    return { id: provider, name: DEFAULT_PROVIDER_NAME }
  }

  override providerRetryPolicy(_provider: string): ResolvedRetryPolicy {
    return this.config.options().retryPolicy
  }

  override listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    return Promise.resolve(this.config.options().models.map(model => modelInfo(provider, model)))
  }

  override resolveModel(
    provider: string,
    model: string,
    _signal?: AbortSignal,
  ): Promise<LlmResolvedModelInfo> {
    const connection = this.config.options()
    const configured = connection.models.find(entry => entry.id === model)
    const fallbackEntry = catalogEntry(model)
    const contextWindow = configured?.contextWindow
      ?? fallbackEntry?.contextWindow
      ?? connection.defaultContextWindow
    const maxTokens = configured?.maxTokens ?? fallbackEntry?.maxTokens ?? connection.maxTokens
    const inputModalities = configured?.inputModalities ?? fallbackEntry?.inputModalities ?? ['text' as const]
    const effortful = configured?.supportsReasoningEffort
      ?? fallbackEntry?.supportsReasoningEffort
      ?? supportsReasoningEffort(model)
    return Promise.resolve({
      ...configured === undefined && fallbackEntry === undefined
        ? { provider, id: model, name: model, inputModalities: ['text' as const] }
        : modelInfo(provider, configured ?? fallbackEntry!),
      context: { contextWindow },
      defaultMaxTokens: maxTokens,
      reasoning: effortful
        ? { efforts: EFFORTFUL_REASONING_EFFORTS, defaultEffort: MAX_REASONING_EFFORT }
        : { efforts: BINARY_REASONING_EFFORTS, defaultEffort: OFF_REASONING_EFFORT },
    })
  }

  async * stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const connection = this.config.options()
    const apiKey = await this.config.resolveApiKey(connection)
    const configured = connection.models.find(entry => entry.id === options.model)
    const fallback = catalogEntry(options.model)
    const modelModalities = configured?.inputModalities
      ?? fallback?.inputModalities
      ?? ['text' as const]
    assertModelAccepts(options.messages, modelModalities)
    const consumer = new AbortController()
    const upstream = options.signal === undefined
      ? consumer.signal
      : AbortSignal.any([options.signal, consumer.signal])
    using watchdog = idleWatchdog(upstream, connection.streamIdleTimeoutMs, STREAM_IDLE_TIMEOUT_CODE)
    const iterator = this.request(
      options,
      watchdog.signal,
      connection,
      apiKey,
      modelModalities,
      () => { watchdog.pulse() },
    )[Symbol.asyncIterator]()
    let exhausted = false
    try {
      while (true) {
        const result = await watchdog.next(iterator)
        if (result.done) {
          exhausted = true
          return
        }
        yield result.value
      }
    } catch (error: unknown) {
      if (timeoutOf(watchdog.signal, STREAM_IDLE_TIMEOUT_CODE) !== undefined) {
        throw new LlmError(
          `Z.AI stream idle timeout after ${connection.streamIdleTimeoutMs}ms`,
          'TIMEOUT',
          { cause: error },
        )
      }
      if (options.signal?.aborted) {
        throw new LlmError('Z.AI request aborted by caller', 'ABORTED', { cause: error })
      }
      if (error instanceof LlmError) throw error
      throw new LlmError(`Z.AI API stream from ${connection.baseURL} failed`, 'TRANSPORT', { cause: error })
    } finally {
      consumer.abort('Z.AI stream consumer stopped')
      if (!exhausted && iterator.return !== undefined) {
        try {
          await iterator.return()
        } catch (_abortedTransportTeardown) {
          // The consumer controller already owns termination; a return-time abort cannot add a second outcome.
        }
      }
    }
  }

  private async * request(
    options: GenerateOptions,
    signal: AbortSignal,
    connection: GlmConnectionOptions,
    apiKey: string,
    modelModalities: readonly import('@deepseek-ai/dsh-llm').ModelModality[],
    onComment: () => void,
  ): AsyncIterable<StreamChunk> {
    const body = serializeRequest(options, connection.defaults, modelModalities)
    const payload = JSON.stringify(body)
    const headers = {
      'authorization': `Bearer ${apiKey}`,
      'content-type': 'application/json',
      'accept': 'text/event-stream',
      'accept-language': 'en-US,en',
      ...attributionHeaders(),
    }

    let response: Response
    try {
      response = await fetch(`${connection.baseURL}/chat/completions`, {
        method: 'POST',
        headers,
        body: payload,
        signal,
      })
    } catch (error: unknown) {
      if (signal.aborted) throw error
      throw new LlmError(
        `Z.AI API request to ${connection.baseURL} failed`,
        'TRANSPORT',
        { cause: error },
      )
    }

    if (!response.ok) {
      let message = `Z.AI API error (HTTP ${response.status})`
      let providerError: WireError['error']
      try {
        const parsed = await response.json() as WireError
        providerError = parsed.error
        if (providerError?.message) message = providerError.message
      } catch {
        // Only swallow error-body parsing: HTTP status still identifies the failure.
      }
      const delay = providerRetryAfterMs(response.headers.get('retry-after'))
      const id = requestId(response.headers)
      throw new LlmError(message, httpErrorCode(response.status, providerError), {
        status: response.status,
        ...delay === undefined ? {} : { providerRetryAfterMs: delay },
        ...id === undefined ? {} : { requestId: id },
      })
    }
    if (!response.body) {
      throw new LlmError('Z.AI API returned no response body', 'EMPTY_RESPONSE')
    }

    yield* translate(parseSse(response.body, onComment))
  }
}

/** Default models listed by discovery consumers when the plugin config is silent. */
export const DEFAULT_GLM_CATALOG: readonly GlmCatalogModel[] = GLM_CATALOG
/** Default model the resolver uses when none is configured. */
export { DEFAULT_GLM_MODEL_ID, PROVIDER as GLM_PROVIDER, DEFAULT_PROVIDER_NAME }
