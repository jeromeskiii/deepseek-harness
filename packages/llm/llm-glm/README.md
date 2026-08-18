# `@deepseek-ai/dsh-llm-glm`

Z.AI (GLM-5.2 / GLM-5.1 / GLM-4.x) chat-completions adapter for the
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) LLM seam.

Registers a single provider route (`z-ai`) backed by Z.AI's
OpenAI-compatible `/chat/completions` endpoint at `https://api.z.ai/api/paas/v4`.

## Models

The default catalog covers every Z.AI flagship through GLM-4.x, including
the 1M-token `glm-5.2` long-horizon model, the binary-thinking `glm-5.1`
and `glm-4.6` chat models, and the vision-capable `glm-4.6v`. Reasoning
effort is honored on `glm-5.2` and future generations; earlier
generations answer with the binary `thinking` toggle only.

| model id     | context | max out | modalities | reasoning effort |
|--------------|---------|---------|------------|------------------|
| glm-5.2      | 1,048,576 | 131,072 | text       | max / high      |
| glm-5.1      | 202,752   | 32,768  | text       | binary only     |
| glm-5        | 202,752   | 32,768  | text       | binary only     |
| glm-5-turbo  | 202,752   | 32,768  | text       | binary only     |
| glm-4.6      | 202,752   | 32,768  | text       | binary only     |
| glm-4.6v     | 131,072   | 32,768  | text+image | binary only     |
| glm-4.5      | 128,000   | 32,768  | text       | binary only     |
| glm-4.5-air  | 128,000   | 32,768  | text       | binary only     |
| glm-4.5-x    | 128,000   | 32,768  | text       | binary only     |

## Configuration

```yaml
- id: llm-glm
  name: '@deepseek-ai/dsh-llm-glm'
  config:
    apiKeyEnv: ZAI_API_KEY
    thinking: enabled
    reasoningEffort: max
    defaultModel: glm-5.2
```

## Credentials

Set `ZAI_API_KEY` in the launching environment, or supply the value
through the credentials service. The web Models page writes the same
key to the credentials service.

## Limitation: reasoning effort is empirical

`reasoning_effort` is documented as a GLM-5.2-and-newer scalar, but the
[empirical probe in `KiwiGaze/glm-for-copilot#7`](https://github.com/KiwiGaze/glm-for-copilot/issues/7)
measured no-op behavior between `max` and `high` on the OpenAI-compatible
`/chat/completions` path — effort is honored only on the Anthropic
-compatible path. The package surfaces effort so the field passes through
unchanged; deployments that need a strictly enforced effort tier should
configure the Anthropic-compatible endpoint instead.

## License

[MIT](../../LICENSE)
