import { describe, expect, it } from 'vitest'
import { BlockAssembler, EMPTY_RESPONSE_CODE } from '@deepseek-ai/dsh-llm'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import { DONE } from '../src/sse.ts'
import { mapFinishReason, mapUsage, translate } from '../src/translate.ts'

async function* feed(...payloads: (string | object)[]): AsyncGenerator<string> {
  for (const payload of payloads) {
    yield typeof payload === 'string' ? payload : JSON.stringify(payload)
  }
}

async function collect(stream: AsyncIterable<StreamChunk>): Promise<StreamChunk[]> {
  const out: StreamChunk[] = []
  for await (const chunk of stream) out.push(chunk)
  return out
}

const firstChunk = { choices: [{ delta: { role: 'assistant', content: null, reasoning_content: '' } }] }

describe('translate: GLM-5.2 thinking + text', () => {
  it('streams reasoning then text as separate blocks', async () => {
    const chunks = await collect(translate(feed(
      firstChunk,
      { choices: [{ delta: { content: null, reasoning_content: 'The user wants a todo app.' } }] },
      { choices: [{ delta: { content: null, reasoning_content: 'Let me scaffold.' } }] },
      { choices: [{ delta: { content: 'I will build the app.', reasoning_content: null } }] },
      { choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 284, completion_tokens: 34 } },
      DONE,
    )))
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'reasoning' },
      { type: 'reasoning-delta', index: 0, text: 'The user wants a todo app.' },
      { type: 'reasoning-delta', index: 0, text: 'Let me scaffold.' },
      { type: 'block-start', index: 1, blockType: 'text' },
      { type: 'text-delta', index: 1, text: 'I will build the app.' },
      { type: 'block-end', index: 0, block: { type: 'reasoning', text: 'The user wants a todo app.Let me scaffold.' } },
      { type: 'block-end', index: 1, block: { type: 'text', text: 'I will build the app.' } },
      { type: 'usage', usage: { inputTokens: 284, outputTokens: 34 } },
      { type: 'finish', reason: { kind: 'stop' } },
    ])
  })

  it('does NOT open a reasoning block for the empty first-chunk signature', async () => {
    const chunks = await collect(translate(feed(
      firstChunk,
      { choices: [{ delta: { content: 'plain answer' } }] },
      { choices: [{ delta: {}, finish_reason: 'stop' }] },
      DONE,
    )))
    expect(chunks.some(chunk => chunk.type === 'block-start' && chunk.blockType === 'reasoning')).toBe(false)
  })
})

describe('translate: tool-call turns from traces', () => {
  it('streams a bash tool-call delta', async () => {
    const chunks = await collect(translate(feed(
      firstChunk,
      { choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_04c71682ec4f47d082056e6c', type: 'function', function: { name: 'bash', arguments: '{"command":' } }] } }] },
      { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '"ls -la /workspace"}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
      DONE,
    )))
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'tool-call' },
      { type: 'tool-call-delta', index: 0, id: 'call_04c71682ec4f47d082056e6c', name: 'bash', argumentsDelta: '{"command":' },
      { type: 'tool-call-delta', index: 0, id: 'call_04c71682ec4f47d082056e6c', name: 'bash', argumentsDelta: '"ls -la /workspace"}' },
      { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'call_04c71682ec4f47d082056e6c', name: 'bash', arguments: '{"command":"ls -la /workspace"}' } },
      { type: 'finish', reason: { kind: 'tool-calls' } },
    ])
  })

  it('assembles into the harness message BlockAssembler expects', async () => {
    const assembler = new BlockAssembler()
    for await (const chunk of translate(feed(
      firstChunk,
      { choices: [{ delta: { content: null, reasoning_content: 'I should check the dir.' } }] },
      { choices: [{ delta: { tool_calls: [{ index: 0, id: 'c1', type: 'function', function: { name: 'bash', arguments: '{"command":"ls"}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
      DONE,
    ))) {
      assembler.push(chunk)
    }
    const result = { message: assembler.message(), finish: assembler.finish }
    expect(result.message.content).toContainEqual({
      type: 'tool-call',
      id: 'c1',
      name: 'bash',
      arguments: '{"command":"ls"}',
    })
    expect(result.finish).toEqual({ kind: 'tool-calls' })
  })
})

describe('mapFinishReason', () => {
  it.each([
    ['stop', { kind: 'stop' }],
    ['tool_calls', { kind: 'tool-calls' }],
    ['length', { kind: 'max-tokens' }],
  ])('maps %s', (wire, expected) => {
    expect(mapFinishReason(wire)).toEqual(expected)
  })

  it.each(['content_filter', 'insufficient_system_resource', 'mystery_reason'])(
    'maps %s to an error kind with the wire code',
    (wire) => {
      expect(mapFinishReason(wire)).toEqual({
        kind: 'error',
        failure: { message: `model stopped: ${wire}`, code: wire.toUpperCase() },
      })
    },
  )
})

describe('mapUsage (GLM-5.2 trace shapes)', () => {
  it('maps the GLM-5.2 trace usage shape', () => {
    expect(mapUsage({
      prompt_tokens: 284,
      completion_tokens: 34,
      total_tokens: 1342,
    })).toEqual({
      inputTokens: 284,
      outputTokens: 34,
    })
  })

  it('maps cache details when present', () => {
    expect(mapUsage({
      prompt_tokens: 1024,
      completion_tokens: 40,
      prompt_tokens_details: { cached_tokens: 768 },
      completion_tokens_details: { reasoning_tokens: 12 },
    })).toEqual({
      inputTokens: 1024,
      outputTokens: 40,
      cacheReadTokens: 768,
      reasoningTokens: 12,
    })
  })

  it('omits optional fields when the wire omits them', () => {
    expect(mapUsage({ prompt_tokens: 10, completion_tokens: 2 }))
      .toEqual({ inputTokens: 10, outputTokens: 2 })
  })
})

describe('translate: defensive branches', () => {
  it('handles tool_call deltas with no id/name (empty-string fallbacks)', async () => {
    const chunks = await collect(translate(feed(
      firstChunk,
      { choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '{}' } }] } }] },
      { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
      DONE,
    )))
    expect(chunks).toEqual([
      { type: 'block-start', index: 0, blockType: 'tool-call' },
      { type: 'tool-call-delta', index: 0, id: '', argumentsDelta: '{}' },
      { type: 'block-end', index: 0, block: { type: 'tool-call', id: '', name: '', arguments: '{}' } },
      { type: 'finish', reason: { kind: 'tool-calls' } },
    ])
  })

  it('rejects a payload stream that never sends [DONE]', async () => {
    await expect(collect(translate(feed(firstChunk)))).rejects.toThrow(/without \[DONE\]/)
  })

  it('throws EMPTY_RESPONSE on a stop with no opened blocks', async () => {
    const chunks = await collect(translate(feed(
      firstChunk,
      { choices: [{ delta: {}, finish_reason: 'stop' }] },
      DONE,
    )))
    expect(chunks).toContainEqual({
      type: 'finish',
      reason: {
        kind: 'error',
        failure: { message: 'model returned a completed response with no content', code: EMPTY_RESPONSE_CODE },
      },
    })
  })
})
