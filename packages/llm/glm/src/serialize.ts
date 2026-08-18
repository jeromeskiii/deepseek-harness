/**
 * Serialize harness messages into Z.AI chat completions. User text is
 * joined; user images become multi-part `image_url` content; assistant text
 * becomes `content`, tool calls become `tool_calls`, reasoning is replayed
 * as `reasoning_content` only on tool-call turns (matching the official
 * passback rule), and tool results become separate `role: tool` messages.
 *
 * Unknown declaration-merged block types retain dsh's documented extension
 * fallback; core image blocks are accepted on vision-capable models.
 *
 * @module dsh-llm-glm/serialize
 */

import { contentHasImage, LlmError } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, GenerateOptions, Message, ModelModality } from '@deepseek-ai/dsh-llm'
import { supportsReasoningEffort as modelSupportsReasoningEffort } from './models.ts'
import type { WireAssistantMessage, WireMessage, WireRequest, WireTool, WireUserContentPart } from './types.ts'

/** Adapter-level request defaults (from plugin config). */
export interface RequestDefaults {
  thinking?: 'enabled' | 'disabled'
  /** Default model for new sessions when no model is configured. */
  defaultModel?: string
  /** Reasoning-effort scalar sent by default; honored only on GLM-5.2 and newer. */
  reasoningEffort?: 'max' | 'high'
}

interface ResolvedThinking {
  thinking?: 'enabled' | 'disabled'
  reasoningEffort?: 'max' | 'high'
}

const ALLOWED_REASONING_EFFORTS = ['max', 'high'] as const
type AllowedReasoningEffort = (typeof ALLOWED_REASONING_EFFORTS)[number]

/** Validate one handoff effort against the Z.AI subset the adapter sends. */
function reasoningEffort(effort: NonNullable<GenerateOptions['reasoningEffort']>): AllowedReasoningEffort {
  if (effort === 'max' || effort === 'high') return effort
  throw new LlmError(
    `Z.AI's GLM catalog accepts reasoning effort "max" or "high" on the OpenAI path; "${effort}" is reserved for other providers`,
    'UNSUPPORTED_REASONING_EFFORT',
  )
}

/**
 * Resolve one legal `thinking` / `reasoning_effort` pair for the wire body.
 *
 * Rules:
 * - `purpose: 'session-title'` always disables thinking (title budget).
 * - `thinking: 'disabled'` plus a non-`off` effort is rejected.
 * - Effort is only attached when {@link modelSupportsReasoningEffort}
 *   reports the model accepts it; otherwise the effort is dropped (but
 *   `UNSUPPORTED_REASONING_EFFORT` is raised when the user explicitly
 *   asked for one), letting older generations still flip the toggle on.
 */
function resolveThinking(options: GenerateOptions, defaults: RequestDefaults, modelId: string): ResolvedThinking {
  if (options.purpose === 'session-title') return { thinking: 'disabled' }
  const configured = defaults.thinking === 'disabled' ? 'disabled' : defaults.thinking
  const requestEffort = options.reasoningEffort
  const defaultEffort = defaults.reasoningEffort
  const effortRaw = requestEffort ?? defaultEffort
  const effort = effortRaw === undefined ? undefined : reasoningEffort(effortRaw)
  // The user asked for a specific effort: respect it when the model accepts.
  if (requestEffort !== undefined) {
    if (configured === 'disabled' && effort !== undefined) {
      throw new LlmError(
        'Z.AI deployment has thinking disabled; reasoningEffort is rejected',
        'UNSUPPORTED_REASONING_EFFORT',
      )
    }
    if (effort !== undefined && !modelSupportsReasoningEffort(modelId)) {
      throw new LlmError(
        `Z.AI model "${modelId}" does not accept reasoning_effort; the OpenAI-compatible chat-completions path treats this model as tooltip-only`,
        'UNSUPPORTED_REASONING_EFFORT',
      )
    }
    return {
      thinking: configured ?? 'enabled',
      ...effort === undefined ? {} : { reasoningEffort: effort },
    }
  }
  // Default path: respect the catalog — older models do not get an effort
  // scalar even when the deployment default names one.
  if (effort !== undefined && !modelSupportsReasoningEffort(modelId)) return configured === undefined ? {} : { thinking: configured }
  return {
    ...configured === undefined ? {} : { thinking: configured },
    ...effort === undefined ? {} : { reasoningEffort: effort },
  }
}

/** Join the text blocks of a user/tool message. */
function flattenText(blocks: ContentBlock[]): string {
  return blocks
    .filter(block => block.type === 'text')
    .map(block => block.text)
    .join('')
}

/**
 * Build a multi-part user message when any block is an image; otherwise
 * return a plain string. Block ordering follows the source order so text
 * preceding an image stays before it.
 */
function userContent(blocks: ContentBlock[], modelModalities: readonly ModelModality[]): string | WireUserContentPart[] {
  const parts: WireUserContentPart[] = []
  let textOnly = true
  for (const block of blocks) {
    if (block.type === 'text') {
      parts.push({ type: 'text', text: block.text })
      continue
    }
    if (block.type === 'image') {
      if (!modelModalities.includes('image')) {
        throw new LlmError(
          'Z.AI model does not accept image content; remove the image attachment or pick a vision-capable GLM (e.g. glm-4.6v)',
          'UNSUPPORTED_CONTENT',
        )
      }
      textOnly = false
      parts.push({ type: 'image_url', image_url: { url: block.attachment.url ?? `attachment:${block.attachment.id}` } })
    }
    // reasoning and tool-result blocks never appear inside a user message;
    // the serializer has already split them out before this runs.
  }
  if (textOnly) {
    return parts.length === 1 && typeof parts[0] === 'object' && parts[0].type === 'text' ? parts[0].text : flattenText(blocks)
  }
  return parts
}

/** Serialize an assistant message (text + reasoning + tool calls). */
function serializeAssistant(message: Message): WireAssistantMessage {
  const text = flattenText(message.content)
  const reasoning = message.content
    .filter(block => block.type === 'reasoning')
    .map(block => block.text)
    .join('')
  const toolCalls = message.content
    .filter(block => block.type === 'tool-call')
    .map(block => ({
      id: block.id,
      type: 'function' as const,
      function: { name: block.name, arguments: block.arguments },
    }))
  return {
    role: 'assistant',
    // Text-less turns send "" — NEVER null. Z.AI rejects null-content
    // assistant messages with a 400 ("content or tool_calls must be set"),
    // and since the message sits durably in the session log, a null here
    // bricks every later turn of that session.
    content: text,
    ...toolCalls.length > 0 && reasoning.length > 0 ? { reasoning_content: reasoning } : {},
    ...toolCalls.length > 0 ? { tool_calls: toolCalls } : {},
  }
}

/**
 * Build the assistant-side message for one user message. Tool-result blocks
 * become standalone `{role: 'tool'}` messages, ordered after any user text.
 * The harness puts each tool result in its own user-role message; dsh-glm
 * expands them into separate wire messages so Z.AI sees a pure tool flow.
 */
function serializeUser(message: Message, modelModalities: readonly ModelModality[]): WireMessage[] {
  const wire: WireMessage[] = []
  const toolResults = message.content.filter(block => block.type === 'tool-result')
  const userBlocks = message.content.filter(block => block.type !== 'tool-result')
  const hasUserMaterial = userBlocks.length > 0 && userBlocks.some(block => block.type === 'text' || block.type === 'image')
  if (hasUserMaterial) {
    wire.push({ role: 'user', content: userContent(userBlocks, modelModalities) })
  }
  for (const result of toolResults) {
    if (result.type !== 'tool-result') continue
    wire.push({
      role: 'tool',
      tool_call_id: result.toolCallId,
      // Empty tool output still needs SOME content on the wire.
      content: flattenText(result.content) || '(no output)',
    })
  }
  return wire
}

/**
 * Serialize the full conversation. Mixed user messages (text + tool
 * results) are split into a user text message followed by one or more
 * `tool` role messages.
 * @param messages - the harness conversation, in order.
 * @param modelModalities - the targeted model's declared input modalities (controls image acceptance).
 * @returns the wire messages; order preserved.
 */
export function serializeMessages(messages: Message[], modelModalities: readonly ModelModality[]): WireMessage[] {
  const wire: WireMessage[] = []
  for (const message of messages) {
    if (message.role === 'system') {
      wire.push({ role: 'system', content: flattenText(message.content) })
      continue
    }
    if (message.role === 'assistant') {
      wire.push(serializeAssistant(message))
      continue
    }
    wire.push(...serializeUser(message, modelModalities))
  }
  return wire
}

/**
 * Build the full wire request. Always streaming (`stream: true`,
 * `include_usage: true`); optional fields are omitted rather than sent as
 * null so provider defaults apply.
 * @param options - the harness request (model, history, system, tools, sampling).
 * @param defaults - adapter-level thinking defaults; undefined fields put nothing on the wire.
 * @param modelModalities - the model's input modalities (drives the image_url acceptance).
 * @returns the chat-completions request body.
 */
export function serializeRequest(
  options: GenerateOptions,
  defaults: RequestDefaults,
  modelModalities: readonly ModelModality[] = ['text'],
): WireRequest {
  const messages: WireMessage[] = []
  if (options.system !== undefined) {
    messages.push({ role: 'system', content: options.system })
  }
  messages.push(...serializeMessages(options.messages, modelModalities))

  const tools: WireTool[] | undefined = options.tools?.map(tool => ({
    type: 'function',
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }))
  const resolvedThinking = resolveThinking(options, defaults, options.model)

  return {
    model: options.model,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    ...resolvedThinking.thinking !== undefined ? { thinking: { type: resolvedThinking.thinking } } : {},
    ...resolvedThinking.reasoningEffort !== undefined
      ? { reasoning_effort: resolvedThinking.reasoningEffort }
      : {},
    ...tools !== undefined && tools.length > 0 ? { tools, tool_stream: true } : {},
    ...options.temperature !== undefined ? { temperature: options.temperature } : {},
    ...options.maxTokens === undefined ? {} : { max_tokens: options.maxTokens },
    ...options.stop !== undefined ? { stop: options.stop } : {},
  }
}

/**
 * Quick pre-flight check that a message stream contains no image content
 * the targeted model rejects. Exposed for the adapter boundary so an image
 * block on a text-only model throws before the wire request goes out.
 * @param messages - the harness conversation to ship.
 * @param modelModalities - the targeted model's declared input modalities.
 * @throws LlmError(`UNSUPPORTED_CONTENT`) when an attached image would be rejected.
 */
export function assertModelAccepts(messages: readonly Message[], modelModalities: readonly ModelModality[]): void {
  if (modelModalities.includes('image')) return
  for (const message of messages) {
    if (contentHasImage(message.content)) {
      throw new LlmError(
        'Z.AI model does not accept image content; pick a vision-capable GLM (e.g. glm-4.6v) for image-bearing requests',
        'UNSUPPORTED_CONTENT',
      )
    }
  }
}

/** Re-export catalog reachability for tests and the adapter boundary. */
export { contentHasImage }
