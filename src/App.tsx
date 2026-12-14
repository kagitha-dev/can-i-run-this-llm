import LlmFitCalculator from './components/LlmFitCalculator';
import { MODELS, fmtGB, need } from './lib/llm-memory';

// The page around the calculator: a short intro, how the estimate works, and a table of every built-in model.

const rows = MODELS.map((m) => ({
  m,
  q4: need(m, 'q4', Math.min(8192, m.maxCtx), 'f16').total,
  q8: m.fixedQuant ? undefined : need(m, 'q8', Math.min(8192, m.maxCtx), 'f16').total,
  long: need(m, 'q4', Math.min(32768, m.maxCtx), 'f16').total,
}));

export default function App() {
  return (
    <>
      <header className="wrap top">
        <a className="brand" href="https://kagitha.com/lab/can-i-run-this-llm">kagitha<span>.</span> lab</a>
        <a className="mono gh" href="https://github.com/kagitha-dev/can-i-run-this-llm">Source on GitHub ↗</a>
      </header>

      <main>
        <section className="wrap hero">
          <div className="label">LOCAL LLM MEMORY CALCULATOR · OLLAMA · GPU, MAC OR CPU</div>
          <h1>Can I run this LLM<span className="dot">?</span></h1>
          <p className="lede">
            Pick your machine and a model, and see how much memory it needs (the model's weights, the context cache and
            the runtime) and whether it runs fast on your GPU, slowly on your CPU, or not at all. Then copy the Ollama
            command. Everything runs in your browser.
          </p>
        </section>

        <section className="wrap tool" aria-label="LLM memory calculator">
          <LlmFitCalculator />
        </section>

        <section className="band">
          <div className="wrap cols">
            <article className="prose">
              <div className="label">HOW THE ESTIMATE WORKS</div>
              <h2>How much RAM and VRAM does an LLM need?</h2>
              <p>Three things fill the memory of a running model:</p>
              <ol>
                <li><strong>The weights.</strong> Parameters × bits per weight. Ollama's default, <code>Q4_K_M</code>, is about 4.85 bits, so an 8B model is about 5 GB. The calculator starts from each model's Ollama download size and scales it for other quantizations.</li>
                <li><strong>The context (KV) cache.</strong> A key and a value vector for every token, in every attention layer that keeps a cache.</li>
                <li><strong>The runtime.</strong> Compute buffers and the engine, about 0.6 GB.</li>
              </ol>
              <pre><code>{`KV cache = 2 × layers × KV heads × head size × tokens × bytes per value

Llama 3.1 8B, 8K tokens, f16:
         = 2 × 32 × 8 × 128 × 8,192 × 2 bytes = 1 GB`}</code></pre>
              <p>Hybrid models such as Qwen 3.5 keep a full cache in only one layer in four, and Gemma 3 and gpt-oss cache only a short sliding window in most layers, so they need far less memory for long contexts.</p>
            </article>
            <aside className="prose">
              <div className="label">WHERE IT RUNS</div>
              <h2>GPU, Mac or CPU.</h2>
              <ul>
                <li><strong>Fits on the GPU</strong>: fast.</li>
                <li><strong>Split between GPU and CPU</strong>: Ollama puts as many layers as fit in VRAM and runs the rest on the CPU. Much slower.</li>
                <li><strong>CPU only</strong>: runs from RAM. Fine for small and mixture-of-experts models.</li>
                <li><strong>Doesn't fit</strong>: the system swaps to disk or the load fails.</li>
              </ul>
              <p>On Apple Silicon, macOS lets the GPU use about two thirds of unified memory by default (three quarters from 64 GB). Check real usage with <code>ollama ps</code> while a model is loaded.</p>
            </aside>
          </div>
        </section>

        <section className="wrap sizes">
          <div className="label">MEMORY NEEDED BY MODEL · 8K CONTEXT UNLESS NOTED</div>
          <h2>RAM and VRAM needed by each model.</h2>
          <div className="tbl">
            <table>
              <thead>
                <tr><th scope="col">Model</th><th scope="col">Ollama tag</th><th scope="col">Q4_K_M · 8K</th><th scope="col">Q8_0 · 8K</th><th scope="col">Q4_K_M · 32K</th></tr>
              </thead>
              <tbody>
                {rows.map(({ m, q4, q8, long }) => (
                  <tr key={m.id}>
                    <th scope="row"><a href={`?model=${m.id}`}>{m.name}</a></th>
                    <td className="mono">{m.tag}</td>
                    <td className="mono">{fmtGB(q4)}</td>
                    <td className="mono">{q8 === undefined ? `${m.fixedQuant} only` : fmtGB(q8)}</td>
                    <td className="mono">{m.maxCtx < 32768 ? `max ${m.maxCtx / 1024}K` : fmtGB(long)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Estimates with an f16 KV cache; <code>OLLAMA_KV_CACHE_TYPE=q8_0</code> roughly halves the cache part. Results are usually within about 10% of what <code>ollama ps</code> reports.</p>
        </section>
      </main>

      <footer className="wrap foot">
        <p>
          Made by <a href="https://kagitha.com">Prasad Kagitha</a> · MIT licensed ·{' '}
          <a href="https://github.com/kagitha-dev/can-i-run-this-llm">GitHub</a> · Learn more about running models locally in{' '}
          <a href="https://kagitha.com/ai/what-is-ollama">What is Ollama?</a>
        </p>
      </footer>
    </>
  );
}
