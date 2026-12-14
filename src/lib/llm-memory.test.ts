import { describe, expect, it } from 'vitest';
import { MODELS, customModel, kvCacheGB, need, suggestions, verdict, weightsGB, type Hardware } from './llm-memory';

const by = (id: string) => {
  const m = MODELS.find((x) => x.id === id);
  if (!m) throw new Error(`no model ${id}`);
  return m;
};

describe('KV cache', () => {
  it('matches the textbook value for Llama 3.1 8B: 128 KiB per token at f16', () => {
    expect(kvCacheGB(by('llama3.1-8b'), 8192, 'f16')).toBeCloseTo(1, 9);
    expect(kvCacheGB(by('llama3.1-8b'), 131072, 'f16')).toBeCloseTo(16, 9);
  });

  it('shrinks with a quantized cache', () => {
    expect(kvCacheGB(by('llama3.1-8b'), 8192, 'q8')).toBeCloseTo(0.53125, 9);
    expect(kvCacheGB(by('llama3.1-8b'), 8192, 'q4')).toBeCloseTo(0.28125, 9);
  });

  it('counts only full-attention layers for hybrid Qwen 3.5', () => {
    // 8 of 32 layers keep a cache: 2 × 8 × 4 heads × 256 × 8192 × 2 bytes = 0.25 GiB
    expect(kvCacheGB(by('qwen3.5-4b'), 8192, 'f16')).toBeCloseTo(0.25, 9);
  });

  it('caps sliding-window layers at the window size for Gemma 3', () => {
    const g = by('gemma3-4b');
    const perTokenLayer = 2 * 4 * 256 * 2;
    const expected = (perTokenLayer * (5 * 32768 + 29 * 1024)) / 1024 ** 3;
    expect(kvCacheGB(g, 32768, 'f16')).toBeCloseTo(expected, 12);
  });
});

describe('weights', () => {
  it('scales the Q4 download by bits per weight', () => {
    expect(weightsGB(by('llama3.1-8b'), 'q8')).toBeCloseTo((4.9 * 8.5) / 4.85, 9);
  });

  it('ignores the quantization for models that ship in one format', () => {
    expect(weightsGB(by('gpt-oss-20b'), 'f16')).toBe(14);
  });
});

describe('verdict', () => {
  const llama = by('llama3.1-8b');
  const n = need(llama, 'q4', 8192, 'f16');
  const at = (h: Hardware) => verdict(n, h, llama).level;

  it('fits on an 8 GB GPU', () => expect(at({ machine: 'gpu', ramGB: 16, vramGB: 8 })).toBe('gpu'));
  it('splits on a 6 GB GPU', () => expect(at({ machine: 'gpu', ramGB: 16, vramGB: 6 })).toBe('split'));
  it('fits a 16 GB Mac GPU share', () => expect(at({ machine: 'apple', ramGB: 16, vramGB: 0 })).toBe('gpu'));
  it('is tight on an 8 GB Mac', () => expect(at({ machine: 'apple', ramGB: 8, vramGB: 0 })).toBe('tight'));
  it('runs on the CPU with 16 GB of RAM', () => expect(at({ machine: 'cpu', ramGB: 16, vramGB: 0 })).toBe('cpu'));
  it("doesn't fit in 4 GB", () => expect(at({ machine: 'cpu', ramGB: 4, vramGB: 0 })).toBe('no'));
});

describe('suggestions and custom models', () => {
  it('lists the biggest GPU fits first', () => {
    const s = suggestions({ machine: 'gpu', ramGB: 32, vramGB: 24 }, 'q4', 8192, 'f16');
    expect(s[0].v.level).toBe('gpu');
    for (let i = 1; i < s.length; i++) {
      if (s[i].v.level === s[i - 1].v.level) expect(s[i].m.paramsB).toBeLessThanOrEqual(s[i - 1].m.paramsB);
    }
  });

  it('estimates a custom model like a typical 8B', () => {
    const c = customModel({ paramsB: 8 });
    expect(c.layers).toBe(32);
    expect(c.kvEstimated).toBe(true);
    expect(kvCacheGB(c, 8192, 'f16')).toBeCloseTo(1, 9);
  });

  it('uses the architecture when given', () => {
    const c = customModel({ paramsB: 14, layers: 40, kvHeads: 8, headDim: 128 });
    expect(c.kvEstimated).toBe(false);
    expect(c.layers).toBe(40);
  });
});
