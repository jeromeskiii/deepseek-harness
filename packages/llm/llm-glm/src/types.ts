/**
 * Z.AI chat-completions wire format (OpenAI-compatible). Types only.
 *
 * Source of truth: Z.AI's official OpenAPI reference at
 * `docs.z.ai/api-reference/llm/chat-completion` and the deep-thinking guide
 * (`docs.z.ai/guides/capabilities/thinking`), cross-checked against the
 * public OpenAI-compat shape (https://api.z.ai/api/paas/v4). The variant
 * fields here are the Z.AI-only ones: `thinking` and `reasoning_effort`
 * on requests, `reasoning_content` on streamed deltas.
 *
 * @module dsh-llm-glm/types
 */

/** Request body for `POST {baseURL}/chat/completions`. */
export interface WireRequest {
  model: string
  messages: WireMessage[]
  stream: true
  /** Always send `include_usage: true` so the trailing usage chunk fires. */
  stream_options: { include_usage: true }
  /** Z.AI thinking toggle (top-level, not inside `extra_body` on the wire). */
  thinking?: { type: 'enabled' | 'disabled' }
  /** Z.AI reasoning-depth scalar; honored on GLM-5.2 and newer per the docs page. */
  reasoning_effort?: 'max' | 'high'
  tools?: WireTool[]
  temperature?: number
  max_tokens?: number
  /** OpenAI `stop`: generation halts as soon as the model produces any one of these strings. */
  stop?: string[]
  /**
   * Opt-in WebSocket transport hint; Z.AI long-running tasks can use
   * `socket` for streaming. The adapter does not honor this today (REST only),
   * but the field is named so configuration that sets it does not fail loudly
   * at the schema.
   */
  tool_stream?: boolean
}

/** System-role message: a single string of instructions. */
export interface WireSystemMessage {
  role: 'system'
  content: string
}

/** User-role message: string for text, array of parts for mixed text + image_url. */
export interface WireUserMessage {
  role: 'user'
  content: string | WireUserContentPart[]
}

/** One part of a multi-part user message; text or image_url. */
export type WireUserContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } }

/** Tool-role message: the result of one tool call, keyed by its call id. */
export interface WireToolMessage {
  role: 'tool'
  tool_call_id: string
  content: string
}

/** One entry of the request `messages` array, discriminated on `role`. */
export type WireMessage =
  | WireSystemMessage
  | WireUserMessage
  | WireAssistantMessage
  | WireToolMessage

/**
 * Assistant-role history message. The harness replays `content: ""` on
 * tool-call-only turns (Z.AI rejects null; some gateways reject null
 * outright) and echoes `reasoning_content` on tool-call turns so the
 * continuation keeps a coherent chain.
 */
export interface WireAssistantMessage {
  role: 'assistant'
  content: string | null
  /** CoT passback; dropped on plain text turns to save tokens. */
  reasoning_content?: string
  tool_calls?: WireToolCall[]
}

/** A completed tool call replayed on an assistant history message. */
export interface WireToolCall {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

/** One entry of the request `tools` array; `parameters` is a JSON Schema object. */
export interface WireTool {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, unknown>
  }
}

/** One parsed SSE `data:` payload (a chat.completion.chunk). */
export interface WireChunk {
  id?: string
  object?: string
  created?: number
  model?: string
  choices?: WireChoice[]
  /** Arrives attached to the finish chunk and/or as a trailing usage-only chunk. */
  usage?: WireUsage | null
}

/** One streamed choice; `finish_reason` is non-null only on its terminal chunk. */
export interface WireChoice {
  index?: number
  delta?: WireDelta
  finish_reason?: string | null
}

/**
 * The incremental content of one streamed choice. Any subset of fields may be
 * present per chunk. `reasoning_content` (Z.AI-specific) anchors the deep
 * thinking trace; the first chunk of a thinking-mode stream carries an empty
 * string here and must not open a reasoning block.
 */
export interface WireDelta {
  role?: string
  content?: string | null
  reasoning_content?: string | null
  tool_calls?: WireToolCallDelta[]
}

/** A streamed fragment of one tool call; deltas sharing an `index` concatenate. */
export interface WireToolCallDelta {
  /** Disambiguates parallel tool calls; stable across a call's deltas. */
  index: number
  /** Present on the first delta of each call only. */
  id?: string
  type?: 'function'
  function?: {
    /** Present on the first delta of each call only. */
    name?: string
    /** Argument JSON fragment (concatenate across deltas). */
    arguments?: string
  }
}

/**
 * Token accounting. `prompt_tokens` INCLUDES cache hits
 * (`prompt_tokens = prompt_cache_hit_tokens + prompt_cache_miss_tokens`);
 * `mapUsage` subtracts them to keep the harness convention of disjoint counts.
 */
export interface WireUsage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens?: number
  prompt_cache_hit_tokens?: number
  prompt_cache_miss_tokens?: number
  prompt_tokens_details?: { cached_tokens?: number }
  completion_tokens_details?: { reasoning_tokens?: number }
}

/** Non-2xx error body. */
export interface WireError {
  error?: { message?: string; type?: string; code?: string }
}
