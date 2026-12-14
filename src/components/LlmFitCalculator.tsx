import { useEffect, useMemo, useState } from 'react';
import {
  customModel, fmtGB, KV_TYPES, MODELS, need, QUANTS, suggestions, trimNum, usable, verdict,
  type Hardware, type KvType, type Machine, type Quant,
} from '../lib/llm-memory';
import './llm-fit.css';

// "Can I run this LLM?" — pick a machine and a model, see the memory it needs and whether it fits.
// Everything is computed in the browser; nothing is sent anywhere.

const RAM = [4, 8, 12, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192];
const VRAM = [2, 4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48, 80];
const CTX = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
const STORE = 'kagitha:llm-fit:v1';

type State = {
  machine: Machine; ramGB: number; vramGB: number;
  modelId: string; quant: Quant; ctx: number; kv: KvType;
  customParams: string; customLayers: string; customKvHeads: string; customHeadDim: string;
};

const DEFAULTS: State = {
  machine: 'gpu', ramGB: 16, vramGB: 8, modelId: 'qwen3.5-9b', quant: 'q4', ctx: 8192, kv: 'f16',
  customParams: '14', customLayers: '', customKvHeads: '', customHeadDim: '',
};

const ctxLabel = (c: number) => (c >= 1024 ? `${c / 1024}K` : String(c));
const num = (s: string) => {
  const x = Number(s.replace(',', '.'));
  return Number.isFinite(x) && x > 0 ? x : undefined;
};
const FAMILIES = [...new Set(MODELS.map((m) => m.family))];

export default function LlmFitCalculator() {
  const [s, setS] = useState<State>(DEFAULTS);
  const [copied, setCopied] = useState(false);
  const set = <K extends keyof State>(k: K, v: State[K]) => setS((p) => ({ ...p, [k]: v }));

  // Restore the last settings, then let a ?model= link (from an article) pick the model.
  useEffect(() => {
    let next = { ...DEFAULTS };
    try {
      const saved = JSON.parse(localStorage.getItem(STORE) ?? 'null');
      if (saved && typeof saved === 'object') next = { ...next, ...saved };
    } catch { /* storage unavailable */ }
    const q = new URLSearchParams(location.search).get('model');
    if (q && (q === 'custom' || MODELS.some((m) => m.id === q))) next.modelId = q;
    setS(next);
  }, []);
  useEffect(() => {
    try { localStorage.setItem(STORE, JSON.stringify(s)); } catch { /* storage unavailable */ }
  }, [s]);

  const isCustom = s.modelId === 'custom';
  const model = useMemo(
    () => isCustom
      ? customModel({ paramsB: num(s.customParams) ?? 1, layers: num(s.customLayers), kvHeads: num(s.customKvHeads), headDim: num(s.customHeadDim) })
      : MODELS.find((m) => m.id === s.modelId) ?? MODELS[0],
    [isCustom, s.modelId, s.customParams, s.customLayers, s.customKvHeads, s.customHeadDim],
  );
  const hw: Hardware = { machine: s.machine, ramGB: s.ramGB, vramGB: s.machine === 'gpu' ? s.vramGB : 0 };
  const ctx = Math.min(s.ctx, model.maxCtx);
  const n = need(model, s.quant, ctx, s.kv);
  const v = verdict(n, hw, model);
  const u = usable(hw);
  const best = useMemo(() => suggestions(hw, s.quant, s.ctx, s.kv).slice(0, 5), [hw.machine, hw.ramGB, hw.vramGB, s.quant, s.ctx, s.kv]);

  const capacity = hw.machine === 'cpu' ? u.ram : hw.machine === 'apple' ? u.gpu : u.gpu;
  const capLabel = hw.machine === 'cpu' ? 'usable RAM' : hw.machine === 'apple' ? 'GPU share of memory' : 'usable VRAM';
  const scale = Math.max(n.total, capacity, 1) * 1.08;
  const pct = (x: number) => `${(x / scale) * 100}%`;

  const envLines = [
    ctx !== 4096 ? `OLLAMA_CONTEXT_LENGTH=${ctx}` : '',
    s.kv !== 'f16' ? 'OLLAMA_FLASH_ATTENTION=1' : '',
    s.kv !== 'f16' ? `OLLAMA_KV_CACHE_TYPE=${s.kv === 'q8' ? 'q8_0' : 'q4_0'}` : '',
  ].filter(Boolean);
  const command = [...envLines.map((e) => `export ${e}`), envLines.length ? 'ollama serve   # restart Ollama with these settings' : '', !isCustom ? `ollama run ${model.tag}` : '']
    .filter(Boolean).join('\n');

  const copy = async () => {
    try { await navigator.clipboard.writeText(command); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* clipboard blocked */ }
  };

  return (
    <div className="cr">
      <div className="cr-grid">
        <form className="cr-inputs" onSubmit={(e) => e.preventDefault()}>
          <fieldset className="cr-card">
            <legend className="mono">01 · YOUR MACHINE</legend>
            <div className="cr-seg" role="radiogroup" aria-label="Machine type">
              {([['gpu', 'NVIDIA / AMD GPU'], ['apple', 'Apple Silicon Mac'], ['cpu', 'No GPU (CPU only)']] as [Machine, string][]).map(([k, label]) => (
                <label key={k} className={s.machine === k ? 'on' : ''}>
                  <input type="radio" name="cr-machine" checked={s.machine === k} onChange={() => set('machine', k)} />
                  {label}
                </label>
              ))}
            </div>
            <div className="cr-row">
              <label className="cr-field">
                <span>{s.machine === 'apple' ? 'Unified memory' : 'System RAM'}</span>
                <select value={s.ramGB} onChange={(e) => set('ramGB', Number(e.currentTarget.value))}>
                  {RAM.map((r) => <option key={r} value={r}>{r} GB</option>)}
                </select>
              </label>
              {s.machine === 'gpu' && (
                <label className="cr-field">
                  <span>GPU memory (VRAM)</span>
                  <select value={s.vramGB} onChange={(e) => set('vramGB', Number(e.currentTarget.value))}>
                    {VRAM.map((r) => <option key={r} value={r}>{r} GB</option>)}
                  </select>
                </label>
              )}
            </div>
            <p className="cr-hint">
              {s.machine === 'apple' && 'Macs share one pool of memory. By default macOS lets the GPU use about two thirds of it (three quarters from 64 GB).'}
              {s.machine === 'gpu' && 'Find VRAM in Task Manager → Performance → GPU (Windows) or with nvidia-smi. Integrated Intel/AMD graphics: choose "No GPU".'}
              {s.machine === 'cpu' && 'Without a GPU, the model runs from RAM on the CPU. It works; it is just slower.'}
            </p>
          </fieldset>

          <fieldset className="cr-card">
            <legend className="mono">02 · THE MODEL</legend>
            <label className="cr-field wide">
              <span>Model</span>
              <select value={s.modelId} onChange={(e) => set('modelId', e.currentTarget.value)}>
                {FAMILIES.map((f) => (
                  <optgroup key={f} label={f}>
                    {MODELS.filter((m) => m.family === f).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                  </optgroup>
                ))}
                <optgroup label="Not in the list?">
                  <option value="custom">Custom model: enter its size…</option>
                </optgroup>
              </select>
            </label>
            {isCustom && (
              <div className="cr-custom">
                <label className="cr-field"><span>Parameters (billions)</span><input inputMode="decimal" value={s.customParams} onChange={(e) => set('customParams', e.currentTarget.value)} /></label>
                <label className="cr-field"><span>Layers <em>optional</em></span><input inputMode="numeric" placeholder="e.g. 48" value={s.customLayers} onChange={(e) => set('customLayers', e.currentTarget.value)} /></label>
                <label className="cr-field"><span>KV heads <em>optional</em></span><input inputMode="numeric" placeholder="e.g. 8" value={s.customKvHeads} onChange={(e) => set('customKvHeads', e.currentTarget.value)} /></label>
                <label className="cr-field"><span>Head size <em>optional</em></span><input inputMode="numeric" placeholder="e.g. 128" value={s.customHeadDim} onChange={(e) => set('customHeadDim', e.currentTarget.value)} /></label>
                <p className="cr-hint">The three optional numbers are <code>num_hidden_layers</code>, <code>num_key_value_heads</code> and <code>head_dim</code> in the model's <code>config.json</code>. Without them the context cache is a rough estimate.</p>
              </div>
            )}
            <div className="cr-field wide">
              <span id="cr-q">Quantization</span>
              <div className="cr-seg small" role="radiogroup" aria-labelledby="cr-q">
                {(Object.keys(QUANTS) as Quant[]).map((q) => (
                  <label key={q} className={`${s.quant === q ? 'on' : ''} ${model.fixedQuant ? 'off' : ''}`}>
                    <input type="radio" name="cr-quant" disabled={!!model.fixedQuant} checked={s.quant === q} onChange={() => set('quant', q)} />
                    {QUANTS[q].label}
                  </label>
                ))}
              </div>
              <p className="cr-hint">{model.fixedQuant ? model.note : QUANTS[s.quant].hint}</p>
            </div>
            <div className="cr-row">
              <label className="cr-field">
                <span>Context length</span>
                <select value={s.ctx} onChange={(e) => set('ctx', Number(e.currentTarget.value))}>
                  {CTX.map((c) => <option key={c} value={c}>{ctxLabel(c)} tokens</option>)}
                </select>
              </label>
              <label className="cr-field">
                <span>KV cache type</span>
                <select value={s.kv} onChange={(e) => set('kv', e.currentTarget.value as KvType)}>
                  {(Object.keys(KV_TYPES) as KvType[]).map((k) => <option key={k} value={k}>{KV_TYPES[k].label}</option>)}
                </select>
              </label>
            </div>
            <p className="cr-hint">
              {ctx < s.ctx ? `This model supports up to ${ctxLabel(model.maxCtx)} tokens, so ${ctxLabel(ctx)} is used. ` : ''}
              Context is how much text the model can see at once. Coding agents need 32K or more; chat is fine with 4K–8K.
            </p>
          </fieldset>
        </form>

        <section className={`cr-result cr-${v.level}`} aria-live="polite" aria-label="Result">
          <div className="mono cr-kicker">THE ANSWER · {model.name.toUpperCase()}</div>
          <div className="cr-verdict">{v.title}</div>
          <div className="cr-need">Needs about <strong>{fmtGB(n.total)}</strong></div>

          <div className="cr-bar" role="img" aria-label={`Weights ${fmtGB(n.weights)}, context cache ${fmtGB(n.kv)}, overhead ${fmtGB(n.overhead)}, against ${fmtGB(capacity)} ${capLabel}`}>
            <span className="w" style={{ width: pct(n.weights) }} />
            <span className="k" style={{ width: pct(n.kv) }} />
            <span className="o" style={{ width: pct(n.overhead) }} />
            {capacity > 0 && <i className={`cap ${capacity / scale > 0.5 ? "to-left" : "to-right"}`} style={{ left: pct(capacity) }}><b className="mono">{fmtGB(capacity)} {capLabel}</b></i>}
          </div>
          <dl className="cr-break">
            <div><dt><span className="sw w" />Model weights</dt><dd>{fmtGB(n.weights)}</dd></div>
            <div><dt><span className="sw k" />Context (KV) cache · {ctxLabel(ctx)}{'kvEstimated' in model && model.kvEstimated ? ' · estimated' : ''}</dt><dd>{fmtGB(n.kv)}</dd></div>
            <div><dt><span className="sw o" />Runtime and buffers</dt><dd>{fmtGB(n.overhead)}</dd></div>
          </dl>
          <p className="cr-detail">{v.detail}</p>

          {command && (
            <div className="cr-cmd">
              <div className="cr-cmd-head">
                <span className="mono small">RUN IT</span>
                <button type="button" className="btn sm" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
              </div>
              <pre className="mono"><code>{command}</code></pre>
              {!isCustom && s.quant !== 'q4' && !model.fixedQuant && (
                <p className="cr-hint">The plain tag downloads Q4_K_M. For {QUANTS[s.quant].label}, pick the matching tag on the model's page in the Ollama library.</p>
              )}
            </div>
          )}
        </section>
      </div>

      <section className="cr-card cr-best" aria-label="Models that fit this machine">
        <div className="mono">03 · WHAT RUNS WELL ON THIS MACHINE · {QUANTS[s.quant].label} · {ctxLabel(s.ctx)} CONTEXT</div>
        {best.length === 0 ? (
          <p className="cr-hint">None of the listed models fit comfortably. Try a shorter context or a quantized KV cache.</p>
        ) : (
          <ol>
            {best.map(({ m, n: bn, v: bv }) => (
              <li key={m.id}>
                <button type="button" className={m.id === s.modelId ? 'on' : ''} onClick={() => set('modelId', m.id)}>
                  <span className="b-name">{m.name}</span>
                  <span className="mono b-need">{fmtGB(bn.total)}</span>
                  <span className={`mono b-lvl ${bv.level}`}>{bv.level === 'gpu' ? 'GPU · fast' : bv.level === 'split' ? `GPU + CPU · ${Math.round(bv.gpuShare * 100)}%` : 'CPU · slow'}</span>
                </button>
              </li>
            ))}
          </ol>
        )}
        <p className="cr-hint">Biggest first among models that run fully on the GPU, then split, then CPU-only. Click one to see its details. Parameters: {trimNum(model.paramsB)}B{model.activeB ? `, ${trimNum(model.activeB)}B active` : ''}.</p>
      </section>
    </div>
  );
}
