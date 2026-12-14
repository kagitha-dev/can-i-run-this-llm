// "Can I run this LLM?" — memory maths for running a model locally (Ollama / llama.cpp style).
// Pure functions, no DOM, so they can be tested on their own.
//
// total = weights + KV cache + runtime overhead
//   weights  ≈ the model's Ollama download at Q4_K_M, scaled by bits per weight for other quantizations
//   KV cache = 2 (K and V) × layers that keep a cache × KV heads × head size × tokens × bytes per value
//   overhead ≈ a fixed allowance for the runtime and compute buffers

export type Quant = 'q4' | 'q5' | 'q6' | 'q8' | 'f16';
export type KvType = 'f16' | 'q8' | 'q4';
export type Machine = 'gpu' | 'apple' | 'cpu';

export type ModelSpec = {
  id: string;
  name: string;
  family: string;
  tag: string; // what to type after `ollama run`
  paramsB: number; // total parameters, billions
  activeB?: number; // active parameters per token, for mixture-of-experts models
  q4GB: number; // Ollama's default (Q4_K_M) download size, GB
  layers: number; // decoder layers
  kvLayers?: number; // layers with a full-context KV cache (hybrid models cache fewer)
  windowLayers?: number; // layers with a sliding-window cache
  window?: number; // sliding window size, tokens
  kvHeads: number;
  headDim: number;
  maxCtx: number; // longest context the model supports, tokens
  fixedQuant?: string; // the model ships in one format (e.g. gpt-oss in MXFP4)
  note?: string;
};

// Bits per weight of each quantization, including the scales stored with the weights.
export const QUANTS: Record<Quant, { label: string; bpw: number; hint: string }> = {
  q4: { label: 'Q4_K_M', bpw: 4.85, hint: "Ollama's default. Best size for the quality." },
  q5: { label: 'Q5_K_M', bpw: 5.7, hint: 'A little better, about 18% bigger.' },
  q6: { label: 'Q6_K', bpw: 6.6, hint: 'Close to the original quality.' },
  q8: { label: 'Q8_0', bpw: 8.5, hint: 'Almost lossless, about 75% bigger than Q4.' },
  f16: { label: 'FP16', bpw: 16, hint: 'Unquantized. Rarely worth it on a laptop.' },
};

export const KV_TYPES: Record<KvType, { label: string; bytes: number; hint: string }> = {
  f16: { label: 'f16 (default)', bytes: 2, hint: 'What Ollama uses unless you change it.' },
  q8: { label: 'q8_0', bytes: 1.0625, hint: 'Half the size, tiny quality loss. Needs flash attention.' },
  q4: { label: 'q4_0', bytes: 0.5625, hint: 'A quarter of the size, some quality loss on long contexts.' },
};

const GB = 1024 ** 3;
export const OVERHEAD_GB = 0.6;

// Built-in models. Architecture from each model's published config; sizes from the Ollama library.
// Qwen 3.5 is hybrid: only every 4th layer uses full attention and keeps a KV cache.
// Gemma 3 and gpt-oss mix sliding-window layers (which cache only the window) with full layers.
export const MODELS: ModelSpec[] = [
  { id: 'qwen3.5-0.8b', name: 'Qwen 3.5 0.8B', family: 'Qwen 3.5', tag: 'qwen3.5:0.8b', paramsB: 0.9, q4GB: 1.0, layers: 24, kvLayers: 6, kvHeads: 2, headDim: 256, maxCtx: 262144 },
  { id: 'qwen3.5-4b', name: 'Qwen 3.5 4B', family: 'Qwen 3.5', tag: 'qwen3.5:4b', paramsB: 4.7, q4GB: 3.4, layers: 32, kvLayers: 8, kvHeads: 4, headDim: 256, maxCtx: 262144 },
  { id: 'qwen3.5-9b', name: 'Qwen 3.5 9B', family: 'Qwen 3.5', tag: 'qwen3.5:9b', paramsB: 9.7, q4GB: 6.6, layers: 32, kvLayers: 8, kvHeads: 4, headDim: 256, maxCtx: 262144 },
  { id: 'qwen3.5-27b', name: 'Qwen 3.5 27B', family: 'Qwen 3.5', tag: 'qwen3.5:27b', paramsB: 27.8, q4GB: 17, layers: 64, kvLayers: 16, kvHeads: 4, headDim: 256, maxCtx: 262144 },
  { id: 'qwen3.5-35b-a3b', name: 'Qwen 3.5 35B-A3B (MoE)', family: 'Qwen 3.5', tag: 'qwen3.5:35b', paramsB: 36, activeB: 3, q4GB: 22, layers: 40, kvLayers: 10, kvHeads: 2, headDim: 256, maxCtx: 262144 },
  { id: 'qwen3-8b', name: 'Qwen 3 8B', family: 'Qwen 3', tag: 'qwen3:8b', paramsB: 8.2, q4GB: 5.2, layers: 36, kvHeads: 8, headDim: 128, maxCtx: 40960 },
  { id: 'qwen3-14b', name: 'Qwen 3 14B', family: 'Qwen 3', tag: 'qwen3:14b', paramsB: 14.8, q4GB: 9.3, layers: 40, kvHeads: 8, headDim: 128, maxCtx: 40960 },
  { id: 'qwen3-30b-a3b', name: 'Qwen 3 30B-A3B (MoE)', family: 'Qwen 3', tag: 'qwen3:30b', paramsB: 30.5, activeB: 3.3, q4GB: 19, layers: 48, kvHeads: 4, headDim: 128, maxCtx: 40960 },
  { id: 'qwen3-32b', name: 'Qwen 3 32B', family: 'Qwen 3', tag: 'qwen3:32b', paramsB: 32.8, q4GB: 20, layers: 64, kvHeads: 8, headDim: 128, maxCtx: 40960 },
  { id: 'llama3.2-1b', name: 'Llama 3.2 1B', family: 'Llama', tag: 'llama3.2:1b', paramsB: 1.24, q4GB: 1.3, layers: 16, kvHeads: 8, headDim: 64, maxCtx: 131072 },
  { id: 'llama3.2-3b', name: 'Llama 3.2 3B', family: 'Llama', tag: 'llama3.2:3b', paramsB: 3.2, q4GB: 2.0, layers: 28, kvHeads: 8, headDim: 128, maxCtx: 131072 },
  { id: 'llama3.1-8b', name: 'Llama 3.1 8B', family: 'Llama', tag: 'llama3.1:8b', paramsB: 8.0, q4GB: 4.9, layers: 32, kvHeads: 8, headDim: 128, maxCtx: 131072 },
  { id: 'llama3.3-70b', name: 'Llama 3.3 70B', family: 'Llama', tag: 'llama3.3:70b', paramsB: 70.6, q4GB: 43, layers: 80, kvHeads: 8, headDim: 128, maxCtx: 131072 },
  { id: 'gemma3-1b', name: 'Gemma 3 1B', family: 'Gemma 3', tag: 'gemma3:1b', paramsB: 1.0, q4GB: 0.8, layers: 26, kvLayers: 4, windowLayers: 22, window: 512, kvHeads: 1, headDim: 256, maxCtx: 32768 },
  { id: 'gemma3-4b', name: 'Gemma 3 4B', family: 'Gemma 3', tag: 'gemma3:4b', paramsB: 4.3, q4GB: 3.3, layers: 34, kvLayers: 5, windowLayers: 29, window: 1024, kvHeads: 4, headDim: 256, maxCtx: 131072 },
  { id: 'gemma3-12b', name: 'Gemma 3 12B', family: 'Gemma 3', tag: 'gemma3:12b', paramsB: 12.2, q4GB: 8.1, layers: 48, kvLayers: 8, windowLayers: 40, window: 1024, kvHeads: 8, headDim: 256, maxCtx: 131072 },
  { id: 'gemma3-27b', name: 'Gemma 3 27B', family: 'Gemma 3', tag: 'gemma3:27b', paramsB: 27.4, q4GB: 17, layers: 62, kvLayers: 10, windowLayers: 52, window: 1024, kvHeads: 16, headDim: 128, maxCtx: 131072 },
  { id: 'mistral-7b', name: 'Mistral 7B', family: 'Mistral', tag: 'mistral:7b', paramsB: 7.25, q4GB: 4.1, layers: 32, kvHeads: 8, headDim: 128, maxCtx: 32768 },
  { id: 'phi4-14b', name: 'Phi-4 14B', family: 'Phi', tag: 'phi4:14b', paramsB: 14.7, q4GB: 9.1, layers: 40, kvHeads: 10, headDim: 128, maxCtx: 16384 },
  { id: 'gpt-oss-20b', name: 'gpt-oss 20B (MoE)', family: 'gpt-oss', tag: 'gpt-oss:20b', paramsB: 21, activeB: 3.6, q4GB: 14, layers: 24, kvLayers: 12, windowLayers: 12, window: 128, kvHeads: 8, headDim: 64, maxCtx: 131072, fixedQuant: 'MXFP4', note: 'Ships in MXFP4 only, so the quantization setting does not apply.' },
  { id: 'gpt-oss-120b', name: 'gpt-oss 120B (MoE)', family: 'gpt-oss', tag: 'gpt-oss:120b', paramsB: 117, activeB: 5.1, q4GB: 65, layers: 36, kvLayers: 18, windowLayers: 18, window: 128, kvHeads: 8, headDim: 64, maxCtx: 131072, fixedQuant: 'MXFP4', note: 'Ships in MXFP4 only, so the quantization setting does not apply.' },
];

export type Custom = { paramsB: number; layers?: number; kvHeads?: number; headDim?: number };

/** A model spec for a model the list doesn't have. Without architecture, the KV cache is estimated. */
export function customModel(c: Custom): ModelSpec & { kvEstimated: boolean } {
  const p = Math.max(0.1, c.paramsB);
  const known = !!(c.layers && c.kvHeads && c.headDim);
  return {
    id: 'custom',
    name: `Custom ${trimNum(p)}B model`,
    family: 'Custom',
    tag: '',
    paramsB: p,
    q4GB: (p * 1e9 * QUANTS.q4.bpw) / 8 / GB,
    // Typical grouped-query attention models: 8 KV heads of 128, and about 32 layers at 8B,
    // growing slowly with size. Only used when the architecture isn't given.
    layers: c.layers ?? Math.round(Math.min(96, Math.max(16, 32 * Math.pow(p / 8, 0.35)))),
    kvHeads: c.kvHeads ?? 8,
    headDim: c.headDim ?? 128,
    maxCtx: 1_048_576,
    kvEstimated: !known,
  };
}

export function weightsGB(m: ModelSpec, q: Quant): number {
  if (m.fixedQuant) return m.q4GB;
  return (m.q4GB * QUANTS[q].bpw) / QUANTS.q4.bpw;
}

export function kvCacheGB(m: ModelSpec, ctx: number, kv: KvType): number {
  const full = m.kvLayers ?? m.layers;
  const windowed = m.windowLayers ?? 0;
  const tokensWindow = Math.min(ctx, m.window ?? ctx);
  const perTokenPerLayer = 2 * m.kvHeads * m.headDim * KV_TYPES[kv].bytes;
  return (perTokenPerLayer * (full * ctx + windowed * tokensWindow)) / GB;
}

export type Need = { weights: number; kv: number; overhead: number; total: number };

export function need(m: ModelSpec, q: Quant, ctx: number, kv: KvType): Need {
  const weights = weightsGB(m, q);
  const kvc = kvCacheGB(m, ctx, kv);
  return { weights, kv: kvc, overhead: OVERHEAD_GB, total: weights + kvc + OVERHEAD_GB };
}

export type Hardware = { machine: Machine; ramGB: number; vramGB: number };

/** Memory the model can really use: the OS, browser and other apps keep some for themselves. */
export function usable(h: Hardware) {
  const ram = Math.max(0, h.ramGB - Math.max(3, h.ramGB * 0.2));
  if (h.machine === 'apple') {
    // macOS lets the GPU use about two thirds of unified memory by default (three quarters on bigger Macs).
    const gpu = h.ramGB * (h.ramGB >= 64 ? 0.75 : 0.67);
    return { gpu, ram };
  }
  if (h.machine === 'gpu') return { gpu: Math.max(0, h.vramGB - 0.5), ram };
  return { gpu: 0, ram };
}

export type Verdict = {
  level: 'gpu' | 'split' | 'cpu' | 'tight' | 'no';
  title: string;
  detail: string;
  gpuShare: number; // 0..1 of the model that fits on the GPU
};

export function verdict(n: Need, h: Hardware, m?: ModelSpec): Verdict {
  const u = usable(h);
  const moe = m?.activeB ? ` It's a mixture-of-experts model with only about ${trimNum(m.activeB)}B parameters active per token, so it runs faster than its size suggests.` : '';
  if (h.machine !== 'cpu' && n.total <= u.gpu) {
    const where = h.machine === 'apple' ? 'in the GPU share of your Mac’s memory' : `in your ${trimNum(h.vramGB)} GB of VRAM`;
    return { level: 'gpu', title: 'Yes, it fits on the GPU', detail: `The whole model fits ${where}, so it should run fast.${moe}`, gpuShare: 1 };
  }
  if (h.machine === 'gpu' && u.gpu > n.overhead && n.total <= u.gpu + u.ram) {
    const share = Math.max(0, Math.min(1, (u.gpu - n.overhead - n.kv) / n.weights));
    return {
      level: 'split',
      title: 'Yes, split between GPU and CPU',
      detail: `About ${Math.round(share * 100)}% of the layers fit in VRAM; Ollama runs the rest on the CPU from system RAM. It works, but expect it to be several times slower than a full GPU fit.${moe}`,
      gpuShare: share,
    };
  }
  if (n.total <= u.ram) {
    const why = h.machine === 'cpu' ? 'There’s no GPU, so it runs on the CPU from RAM.' : h.machine === 'apple' ? 'It’s bigger than the share of memory macOS gives the GPU, so most of it runs on the CPU.' : 'It doesn’t fit in VRAM, so it runs on the CPU from RAM.';
    return { level: 'cpu', title: 'Yes, but slowly, on the CPU', detail: `${why} Fine for short answers and testing; slow for chat.${moe || ' Smaller and mixture-of-experts models feel much faster on a CPU.'}`, gpuShare: 0 };
  }
  if (n.total <= h.ramGB - 1.5) {
    return { level: 'tight', title: 'Only just, if you close other apps', detail: 'It fits in your RAM only if little else is running, and the system may start swapping to disk, which makes it very slow. A smaller quantization or a shorter context makes it comfortable.', gpuShare: 0 };
  }
  return { level: 'no', title: 'No, it won’t fit', detail: 'The model needs more memory than this machine can give it. Try a smaller quantization, a shorter context, a quantized KV cache, or a smaller model.', gpuShare: 0 };
}

/** The models from the list that run on this hardware at these settings, best first. */
export function suggestions(h: Hardware, q: Quant, ctx: number, kv: KvType) {
  return MODELS.map((m) => {
    const c = Math.min(ctx, m.maxCtx);
    const n = need(m, q, c, kv);
    return { m, n, v: verdict(n, h, m) };
  })
    .filter((x) => x.v.level !== 'no' && x.v.level !== 'tight')
    .sort((a, b) => rank(b.v.level) - rank(a.v.level) || b.m.paramsB - a.m.paramsB);
}

const rank = (l: Verdict['level']) => ({ gpu: 4, split: 3, cpu: 2, tight: 1, no: 0 })[l];

export function trimNum(x: number, digits = 1) {
  return Number(x.toFixed(digits)).toString();
}

export function fmtGB(x: number) {
  return x < 1 ? `${Math.round(x * 1024)} MB` : `${x.toFixed(1)} GB`;
}
