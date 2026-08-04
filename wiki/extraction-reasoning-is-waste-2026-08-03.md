# Extraction does not need reasoning — measured on NRP, 2026-08-03

Four-pass extraction asks the model for structured JSON. Any reasoning it emits
first is thrown away, and worse, it is billed against `max_tokens`, so a model
that reasons at length can run out of budget before finishing the JSON.

**Date:** 2026-08-03
**Endpoint:** NRP / Nautilus (`https://ellm.nrp-nautilus.io/v1`)
**Method:** same prompt, `max_tokens=1024`, `temperature=0.0`, one call per cell

## What the model names actually serve

The NRP aliases hide the real models, and the sizes are not what the names suggest.

| alias | served model |
|---|---|
| `gemma` | `google/gemma-4-31B-it-qat-w4a16-ct` |
| `qwen3-small` | `Qwen/Qwen3.6-27B` |
| `gpt-oss` | `openai/gpt-oss-120b` |

## Turning reasoning off

| model | no flag sent | `enable_thinking=False` |
|---|---|---|
| gemma | 5.3s, reasoning 877 chars, content 599 chars, 363 completion tokens | **2.6s, reasoning 0, content 839 chars, 183 tokens** |
| qwen3-small | 16.8s, reasoning 2395 chars, content 1008 chars, 806 tokens | **4.0s, reasoning 0, content 906 chars, 192 tokens** |

qwen3-small runs 4.2x faster and gemma 2x. Content gets *more* complete rather
than less (gemma 599 → 839 chars), because the budget is no longer spent on
reasoning before the JSON starts.

## Only one flag works

| flag | gemma | qwen3-small | gpt-oss |
|---|---|---|---|
| `chat_template_kwargs.enable_thinking=False` | reasoning 0 | reasoning 0 | ignored, still 2183 chars |
| `chat_template_kwargs.thinking=False` | no effect (877) | barely (2030) | not tested |
| `reasoning_effort=low` | no effect (877) | no effect | 2183 → 805 chars |

`enable_thinking` is a qwen3-style chat-template argument, and gemma-4 honours it
too. `reasoning_effort` is the OpenAI-style field and only gpt-oss reads it.
Nothing turns gpt-oss's reasoning off completely.

## The pipeline already does this

`OpenAILikeClient.__init__` defaults `enable_thinking=False` and
`factory.get_llm` never overrides it, so every call routed through `get_llm`
already sends the flag. The measured production rates (11–12 notes/min per model
at 9 concurrent) are therefore already reasoning-free; there is no hidden 2–4x
left to claim.

The trap is testing with a bare `OpenAI()` client. That path sends no flag, so it
reports the slow reasoning-on numbers, which are not what production does. An
earlier diagnosis in this project mistook exactly that for a broken gemma
replica, and a health probe built on `max_tokens=64` compounded it by reporting
"empty content" for hours while gemma was answering the real extraction prompt
in 3.3s. 64 tokens is less than gemma's 877-character reasoning block.

## Consequence for gpt-oss

gpt-oss-120b cannot be made to skip reasoning, and at 120B it is slow regardless:
90–126s for one realistic extraction call, against 3.3–7.7s for the other two.
Extrapolated over core134 that is 12–17 days, so it was dropped from the
2026-08-03 extraction-model comparison.
