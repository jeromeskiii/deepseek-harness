import type { ModelModality } from '@deepseek-ai/dsh-llm'

/** One entry on the curated GLM catalog. */
export interface GlmCatalogModel {
  /** Wire model id accepted by the Z.AI endpoint. */
  id: string
  /** Selector label; defaults to {@link id}. */
  name?: string
  /** Optional selector detail. */
  description?: string
  /** Combined request/response context capacity in tokens. */
  contextWindow: number
  /** Per-request output cap in tokens. */
  maxTokens: number
  /** Accepted request modalities; `['text']` is the floor every GLM chat model carries. */
  inputModalities: readonly ModelModality[]
  /** Whether the model documents an effort scalar on the OpenAI-compatible path. */
  supportsReasoningEffort: boolean
  /** Whether the model accepts the Z.AI `web_search` tool. */
  webSearch: boolean
}

/**
 * Whether the Z.AI `thinking.type` toggle is meaningful for a model id.
 * Every flag-ship and most GLM-4.x models accept `enabled | disabled`; this
 * stays true for the curated catalog so the schema can declare the same shape
 * for every entry. Reserved for fine-grained gating if Z.AI ships a generation
 * that omits the toggle.
 */
export function supportsThinkingToggle(): boolean {
  return true
}

/**
 * Whether a GLM id accepts the `reasoning_effort` scalar on the
 * OpenAI `/chat/completions` path.
 *
 * The Z.AI docs page (2026-08) lists reasoning_effort as a GLM-5.2-and-newer
 * capability, with a wider vocabulary (`max`/`xhigh`/`high`/`medium`/`low`/
 * `minimal`/`none`). The OpenAI-compatible endpoint accepts the field on
 * GLM-5.2 but the empirical probe in `KiwiGaze/glm-for-copilot#7` measured
 * no-op behavior between `max` and `high` on the chat-completions path —
 * effort is honored only on the Anthropic-compatible endpoint. The curated
 * catalog therefore accepts effort on `glm-5.2+` for the request body, and
 * the consumer is responsible for not overselling the UI affordance.
 *
 * Accepts `glm-5.2`, `glm-5.3`, `glm-6`, future majors, and revision-suffixed
 * ids (`glm-5.2-0626`), rejects `glm-5.1`/`glm-5`/`glm-5-turbo`/`glm-5v-turbo`
 * and the `glm-Nv` vision family.
 * @param modelId - exact wire model id passed to the adapter.
 * @returns `true` when the id resolves to GLM-5.2 or newer.
 */
export function supportsReasoningEffort(modelId: string): boolean {
  const lowered = modelId.trim().toLowerCase()
  // Vision family (e.g. glm-5v-turbo) occupies the numeric slot between
  // major and minor: reject it before the numeric test, since `glm-5v` would
  // otherwise be parsed as major=5, minor=NaN.
  if (/glm-\d+v/i.test(lowered)) return false
  const match = /^glm-(\d+)(?:\.(\d+))?/.exec(lowered)
  if (match === null) return false
  const major = Number(match[1])
  const minor = match[2] === undefined ? 0 : Number(match[2])
  if (major > 5) return true
  if (major < 5) return false
  return minor >= 2
}

/**
 * The curated Z.AI catalog as of 2026-08-18.
 *
 * Context capacities match the empirical needle-in-a-haystack probe in
 * `NousResearch/hermes-agent#45695` for GLM-5.2 (1,048,576 = 1M) and the
 * earlier generations published on Z.AI's model index. `glm-4.5-air` cap is
 * the published 128K. Output caps are Z.AI's documented maximum; `glm-5.2`
 * is published at 128K with a streaming 131,072 observed ceiling.
 */
export const GLM_CATALOG: readonly GlmCatalogModel[] = Object.freeze([
  {
    id: 'glm-5.2',
    name: 'GLM-5.2',
    description: 'Flagship long-horizon coding model, 1M solid context, thinking-mode reasoning.',
    contextWindow: 1_048_576,
    maxTokens: 131_072,
    inputModalities: ['text'],
    supportsReasoningEffort: true,
    webSearch: true,
  },
  {
    id: 'glm-5.1',
    name: 'GLM-5.1',
    description: 'Agentic coding model, prior flagship, 200K context with binary thinking toggle.',
    contextWindow: 202_752,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-5',
    name: 'GLM-5',
    description: 'Long-horizon flagship predecessor, sparse-attention DSA architecture.',
    contextWindow: 202_752,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-5-turbo',
    name: 'GLM-5-Turbo',
    description: 'Lower-latency GLM-5 generation with reduced reasoning cost.',
    contextWindow: 202_752,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-4.6',
    name: 'GLM-4.6',
    description: 'Mid-generation chat model with binary thinking toggle.',
    contextWindow: 202_752,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-4.6v',
    name: 'GLM-4.6V',
    description: 'Vision-capable GLM-4.6 sibling; accepts image_url inputs.',
    contextWindow: 131_072,
    maxTokens: 32_768,
    inputModalities: ['text', 'image'],
    supportsReasoningEffort: false,
    webSearch: false,
  },
  {
    id: 'glm-4.5',
    name: 'GLM-4.5',
    description: 'Earlier chat model, 128K context, binary thinking toggle.',
    contextWindow: 128_000,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-4.5-air',
    name: 'GLM-4.5-Air',
    description: 'Lightweight GLM-4.5 variant, 128K context, lower per-request cost.',
    contextWindow: 128_000,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
  {
    id: 'glm-4.5-x',
    name: 'GLM-4.5-X',
    description: 'Higher-output variant of GLM-4.5, longer generation budget.',
    contextWindow: 128_000,
    maxTokens: 32_768,
    inputModalities: ['text'],
    supportsReasoningEffort: false,
    webSearch: true,
  },
])

/** The default model the catalog advertises for new sessions. */
export const DEFAULT_GLM_MODEL_ID = 'glm-5.2'

/** Resolve one catalog entry by id; returns `undefined` when absent. */
export function catalogEntry(id: string): GlmCatalogModel | undefined {
  return GLM_CATALOG.find(entry => entry.id === id)
}

/**
 * Assert one catalog entry has every required fact at module load; bails loud
 * when the curate step has not picked up a future-required field.
 */
function assertCatalogValid(): void {
  const seen = new Set<string>()
  for (const entry of GLM_CATALOG) {
    if (entry.id.length === 0) throw new Error('llm-glm: catalog contains an empty model id')
    if (seen.has(entry.id)) throw new Error(`llm-glm: duplicate catalog model "${entry.id}"`)
    seen.add(entry.id)
    if (!Number.isInteger(entry.contextWindow) || entry.contextWindow <= 0) {
      throw new Error(`llm-glm: catalog model "${entry.id}" contextWindow must be a positive integer`)
    }
    if (!Number.isInteger(entry.maxTokens) || entry.maxTokens <= 0) {
      throw new Error(`llm-glm: catalog model "${entry.id}" maxTokens must be a positive integer`)
    }
    if (entry.inputModalities.length === 0) {
      throw new Error(`llm-glm: catalog model "${entry.id}" must declare at least one input modality`)
    }
  }
}
assertCatalogValid()
