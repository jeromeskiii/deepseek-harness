import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { serializeMessages, serializeRequest } from '../src/serialize.ts'
import {
  bashToolResult, todoConversation, todoFinalAssistant, todoFirstAssistant, todoUserMessage,
} from './fixtures.ts'

function request(overrides: Partial<GenerateOptions> = {}): GenerateOptions {
  return { provider: 'z-ai', model: 'glm-5.2', messages: [], ...overrides }
}

describe('serializeMessages (GLM-5.2-Agent trace scenarios)', () => {
  it('maps a plain user task from a trace', () => {
    const wire = serializeMessages([todoUserMessage()], ['text'])
    expect(wire).toEqual([{ role: 'user', content: 'Build a simple todo list app in React' }])
  })

  it('serializes thinking + tool-call assistant turn', () => {
    const wire = serializeMessages([todoFirstAssistant()], ['text'])
    expect(wire).toEqual([{
      role: 'assistant',
      content: '',
      reasoning_content: 'The user wants a simple todo list app in React. Let me check the current directory first.',
      tool_calls: [{
        id: 'call_04c71682ec4f47d082056e6c',
        type: 'function',
        function: { name: 'bash', arguments: '{"command":"ls -la /workspace"}' },
      }],
    }])
  })

  it('maps an empty-content assistant turn when there is thinking only', () => {
    const wire = serializeMessages([todoFirstAssistant()], ['text'])
    expect(wire[0]).toEqual(expect.objectContaining({ content: '' }))
  })

  it('maps a tool result to a wire tool message', () => {
    const wire = serializeMessages([bashToolResult()], ['text'])
    expect(wire).toEqual([{
      role: 'tool',
      tool_call_id: 'call_04c71682ec4f47d082056e6c',
      content: 'total 4\ndrwxrwxrwx 1 codex codex 128 Jun 19 19:53 .\ndrwxr-xr-x 1 root  root   20 Jun 19 19:53 ..',
    }])
  })

  it('splits a mixed user message into user text + tool wire messages', () => {
    const wire = serializeMessages([bashToolResult()], ['text'])
    // Tool results in the wire go as role:'tool', not as user text.
    expect(wire.filter(m => m.role === 'tool').length).toBe(1)
  })

  it('serializes a full trace conversation preserving order', () => {
    const messages = todoConversation()
    const wire = serializeMessages(messages, ['text'])
    expect(wire.map(m => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'tool', 'assistant'])
  })

  it('drops reasoning_content from a text-only final assistant turn', () => {
    const wire = serializeMessages([todoFinalAssistant()], ['text'])
    expect(wire[0]).toEqual({ role: 'assistant', content: 'Build succeeds. The todo app is ready in `/workspace/todo-app`.' })
    expect('reasoning_content' in wire[0]).toBe(false)
  })
})

describe('serializeRequest', () => {
  it('builds the wire request body with messages, stream, and tools', () => {
    const body = serializeRequest(
      request({
        model: 'glm-5.2',
        messages: todoConversation(),
        tools: [{
          name: 'bash',
          description: 'Run shell commands in the workspace.',
          parameters: { type: 'object', properties: { command: { type: 'string' } } },
        }],
      }),
      { defaultModel: 'glm-5.2' },
      ['text'],
    )
    expect(body.model).toBe('glm-5.2')
    expect(body.stream).toBe(true)
    expect(body.stream_options).toEqual({ include_usage: true })
    expect(body.tools).toHaveLength(1)
    expect(body.messages.length).toBe(6)
    expect(body.messages[0]).toEqual({ role: 'user', content: 'Build a simple todo list app in React' })
  })
})
