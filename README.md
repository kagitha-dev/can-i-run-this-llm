# Can I run this LLM?

**A free, in-browser RAM and VRAM calculator for running LLMs locally.** Pick your machine and a model, and see how much memory it needs at each quantization and context length, whether it runs on your GPU, your Mac or only your CPU, and the Ollama command to run it.

**Live:** [kagitha.com/lab/can-i-run-this-llm](https://kagitha.com/lab/can-i-run-this-llm)

![The calculator: a GPU with 8 GB of VRAM and Qwen 3.5 9B at Q4_K_M with an 8K context. The answer says it fits on the GPU and needs about 7.4 GB: 6.6 GB of weights, 256 MB of KV cache and 614 MB of runtime, with the Ollama command to run it.](docs/screenshot.png)

## What it does

- **Your machine:** an NVIDIA or AMD GPU (with its VRAM), an Apple Silicon Mac (unified memory), or CPU only.
- **The model:** 21 popular Ollama models (Qwen 3.5, Qwen 3, Llama 3.x, Gemma 3, Mistral, Phi-4, gpt-oss), or **any model** by its parameter count.
- **Settings:** quantization (Q4_K_M, Q5_K_M, Q6_K, Q8_0, FP16), context length (2K to 128K) and KV cache type (f16, q8_0, q4_0).
- **The answer:** fits on the GPU, split between GPU and CPU (with the share on the GPU), CPU only, only just, or doesn't fit, with a breakdown of weights, KV cache and runtime.
- **What runs well on this machine:** the biggest listed models that fit.
- **Run it:** the `ollama run` command, plus the `OLLAMA_CONTEXT_LENGTH` and KV cache settings when you need them.

Everything runs in your browser. Nothing is sent anywhere; your last settings are kept in `localStorage`. Link to a model with `?model=<id>`, for example `?model=llama3.1-8b`.

## How the estimate works

```
total memory = weights + KV cache + runtime

weights  ≈ the model's Ollama download at Q4_K_M, scaled by bits per weight
KV cache = 2 × layers with a cache × KV heads × head size × tokens × bytes per value
runtime  ≈ 0.6 GB for the engine and compute buffers
```

For example, Llama 3.1 8B with an 8K context and an f16 cache:

```
KV cache = 2 × 32 × 8 × 128 × 8,192 × 2 bytes = 1 GiB
```

The calculator knows about newer attention designs that cache much less:

- **Hybrid attention (Qwen 3.5):** only every fourth layer uses full attention and keeps a cache.
- **Sliding windows (Gemma 3, gpt-oss):** most layers cache only the last few hundred or thousand tokens.
- **Mixture of experts (Qwen 3.5 35B-A3B, Qwen 3 30B-A3B, gpt-oss):** need the memory of their full size, but run at the speed of their active part.

**Where it fits.** The usable memory leaves room for the operating system and other apps:

| Machine | Usable for the model |
|---|---|
| NVIDIA / AMD GPU | VRAM minus 0.5 GB; the rest can spill to system RAM (slower) |
| Apple Silicon Mac | about two thirds of unified memory for the GPU (three quarters from 64 GB), the macOS default |
| CPU only | RAM minus the larger of 3 GB or 20% |

The results are **estimates**, usually within about 10% of what `ollama ps` reports. Real use also depends on the Ollama version, image input on vision models and what else is running.

## Run it locally

You need Node.js 22 or newer.

```bash
git clone https://github.com/kagitha-dev/can-i-run-this-llm
cd can-i-run-this-llm
npm install
npm run dev        # http://localhost:5173
```

Other commands:

```bash
npm test           # unit tests for the memory maths (Vitest)
npm run build      # type-check and build to dist/
npm run preview    # serve the built site
```

## Deploy

`dist/` is a static site: host it anywhere. The included workflow, `.github/workflows/deploy.yml`, tests, builds and deploys to **GitHub Pages** on every push to `main`. Turn it on once in the repository's **Settings → Pages → Build and deployment → Source: GitHub Actions**. The site is then served at `https://kagitha-dev.github.io/can-i-run-this-llm/`.

## Project layout

```
src/
  lib/llm-memory.ts          the model list and all the maths (pure functions, no DOM)
  lib/llm-memory.test.ts     tests for the maths
  components/
    LlmFitCalculator.tsx     the calculator (React)
    llm-fit.css              its styles, all prefixed cr-
  App.tsx                    the page: intro, how it works, table of models
  main.tsx, styles.css       entry point and page styles
```

## Add a model

Add an entry to `MODELS` in [`src/lib/llm-memory.ts`](src/lib/llm-memory.ts):

```ts
{
  id: 'llama3.1-8b',        // used in ?model= links
  name: 'Llama 3.1 8B',
  family: 'Llama',          // groups the dropdown
  tag: 'llama3.1:8b',       // what you type after `ollama run`
  paramsB: 8.0,             // total parameters, in billions
  q4GB: 4.9,                // the default download size on ollama.com
  layers: 32,               // num_hidden_layers in config.json
  kvHeads: 8,               // num_key_value_heads
  headDim: 128,             // head_dim (or hidden_size / num_attention_heads)
  maxCtx: 131072,           // the longest context the model supports
}
```

Optional fields:

- `activeB` for mixture-of-experts models: active parameters per token.
- `kvLayers` for hybrid models: how many layers keep a full-context cache.
- `windowLayers` and `window` for sliding-window models: how many layers cache only a window, and its size in tokens.
- `fixedQuant` and `note` for models that ship in a single format.

Take the numbers from the model's `config.json` on Hugging Face and its page in the [Ollama library](https://ollama.com/library), then run `npm test`. Pull requests with new models are welcome; please link both sources in the description.

## License

[MIT](LICENSE) © Prasad Kagitha. Learn more about running models locally at [kagitha.com](https://kagitha.com/ai/what-is-ollama).
