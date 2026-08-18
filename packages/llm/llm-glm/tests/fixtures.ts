/**
 * Test fixtures modeled on real GLM-5.2 agent traces from
 * `AletheiaResearch/GLM-5.2-Agent` (TeichAI-generated sessions captured via
 * OpenRouter `z-ai/glm-5.2`). The conversations exercise the exact wire
 * shapes the adapter must serialize: thinking + tool-call turns, multi-part
 * tool results, and text-only finishes.
 */

import { CallId, createAssistantMessage, createToolResultMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { Message } from '@deepseek-ai/dsh-llm'

/** A user message from a trace: plain text task. */
export function todoUserMessage(): Message {
  return createUserMessage({
    content: [{ type: 'text', text: 'Build a simple todo list app in React' }],
    source: { kind: 'plugin', plugin: 'test' },
  })
}

/** The first assistant turn: reasoning then a `bash` tool call. */
export function todoFirstAssistant(): Message {
  return createAssistantMessage({
    content: [
      { type: 'reasoning', text: 'The user wants a simple todo list app in React. Let me check the current directory first.' },
      { type: 'tool-call', id: CallId('call_04c71682ec4f47d082056e6c'), name: 'bash', arguments: '{"command":"ls -la /workspace"}' },
    ],
    source: { provider: 'z-ai', model: 'glm-5.2' },
  })
}

/** The `bash` tool result the harness would store. */
export function bashToolResult(): Message {
  return createToolResultMessage({
    callId: CallId('call_04c71682ec4f47d082056e6c'),
    content: [{ type: 'text', text: 'total 4\ndrwxrwxrwx 1 codex codex 128 Jun 19 19:53 .\ndrwxr-xr-x 1 root  root   20 Jun 19 19:53 ..' }],
    isError: false,
  })
}

/** Assistant turn with reasoning, text, and a `write` tool call. */
export function todoWriteAssistant(): Message {
  return createAssistantMessage({
    content: [
      { type: 'reasoning', text: 'Empty workspace. Let me build a simple React todo app.' },
      { type: 'text', text: "I'll build a simple React todo list app using Vite. Let me scaffold the project files." },
      { type: 'tool-call', id: CallId('call_04e3129a2e4d4ceaa1c89182'), name: 'write', arguments: '{"content":"{\\"name\\":\\"todo-app\\"}"}' },
    ],
    source: { provider: 'z-ai', model: 'glm-5.2' },
  })
}

/** A tool result for the `write` tool. */
export function writeToolResult(callId: string, text: string): Message {
  return createToolResultMessage({
    callId: CallId(callId),
    content: [{ type: 'text', text }],
    isError: false,
  })
}

/** Final assistant turn: plain text only, no tools. */
export function todoFinalAssistant(): Message {
  return createAssistantMessage({
    content: [{ type: 'text', text: 'Build succeeds. The todo app is ready in `/workspace/todo-app`.' }],
    source: { provider: 'z-ai', model: 'glm-5.2' },
  })
}

/** Full conversation replicating the todo trace flow. */
export function todoConversation(): Message[] {
  return [
    todoUserMessage(),
    todoFirstAssistant(),
    bashToolResult(),
    todoWriteAssistant(),
    writeToolResult('call_04e3129a2e4d4ceaa1c89182', 'Successfully wrote 345 bytes to /workspace/todo-app/package.json'),
    todoFinalAssistant(),
  ]
}
