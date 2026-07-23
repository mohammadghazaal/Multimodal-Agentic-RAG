import { useState, useRef, useEffect } from "react";

// Empty string means "use relative paths" -> works with both:
//   - Vite dev proxy (npm run dev) forwarding /api -> localhost:8000
//   - nginx in production forwarding /api -> backend:8000
// Override with VITE_API_URL if you need to point elsewhere.
const API = import.meta.env.VITE_API_URL || "";

const NO_ANSWER = [
  "does not mention", "does not contain", "doesn't mention", "doesn't contain",
  "no information", "not mentioned", "context does not", "cannot find",
  "can't find", "does not specify", "no relevant information", "not provided",
  "does not include", "doesn't include", "not available in"
];

function isNoAnswer(text) {
  const t = text.toLowerCase();
  return NO_ANSWER.some((p) => t.includes(p));
}

function citedIndices(t) {
  if (isNoAnswer(t)) return new Set();
  return new Set([...t.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));
}

const STAGES = [
  "Routing query…",
  "Searching vectors + keywords…",
  "Reranking candidates…",
  "Generating answer…"
];

function CubeLoader({ stage = 0 }) {
  return (
    <div className="cube-loader">
      <div className="cube-wrapper">
        <div className="particle-ring" />
        <div className="particle-ring-2" />
        <div className="cube-scene">
          <div className="cube">
            <div className="cube-face" />
            <div className="cube-face" />
            <div className="cube-face" />
            <div className="cube-face" />
            <div className="cube-face" />
            <div className="cube-face" />
          </div>
        </div>
      </div>
      <div className="loader-text">
        <div className="loader-stage">{STAGES[stage]}</div>
        <div className="pipeline-dots">
          {STAGES.map((_, i) => (
            <div key={i} className={`pip-dot ${i < stage ? "done" : i === stage ? "active" : ""}`} />
          ))}
        </div>
        <div className="loader-sub">pipeline active</div>
      </div>
    </div>
  );
}

function makeChat() {
  return { id: crypto.randomUUID().slice(0, 8), title: "New chat", messages: [] };
}

export default function App() {
  const [sessionId] = useState(() => {
    const saved = localStorage.getItem("sid");
    if (saved) return saved;
    const id = crypto.randomUUID();
    localStorage.setItem("sid", id);
    return id;
  });
  const [track, setTrack] = useState("text");
  const [docs, setDocs] = useState([]);
  const [scope, setScope] = useState("");
  const [info, setInfo] = useState(null);

  const [chats, setChats] = useState(() => {
    const saved = localStorage.getItem("chats");
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        if (parsed.length > 0) return parsed;
      } catch {}
    }
    return [makeChat()];
  });
  const [activeChatId, setActiveChatId] = useState(() => {
    const saved = localStorage.getItem("activeChatId");
    return saved || chats[0].id;
  });

  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [thinking, setThinking] = useState(false);
  const [loaderStage, setLoaderStage] = useState(0);
  const [toast, setToast] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    localStorage.setItem("chats", JSON.stringify(chats));
  }, [chats]);
  useEffect(() => {
    localStorage.setItem("activeChatId", activeChatId);
  }, [activeChatId]);

  useEffect(() => { fetch(`${API}/api/info`).then((r) => r.json()).then(setInfo).catch(() => {}); }, []);

  const activeChat = chats.find((c) => c.id === activeChatId) || chats[0];
  const messages = activeChat.messages;

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const flash = (msg) => { setToast(msg); setTimeout(() => setToast(""), 4000); };

  function newChat() {
    if (activeChat.title === "New chat" && activeChat.messages.length === 0) return;
    const chat = makeChat();
    setChats((c) => [chat, ...c]);
    setActiveChatId(chat.id);
  }

  function deleteChat(id) {
    setChats((prev) => {
      const rest = prev.filter((c) => c.id !== id);
      if (rest.length === 0) {
        const fresh = makeChat();
        setActiveChatId(fresh.id);
        return [fresh];
      }
      if (activeChatId === id) {
        setActiveChatId(rest[0].id);
      }
      return rest;
    });
  }

  function updateActiveMessages(fn) {
    setChats((prev) => prev.map((c) =>
      c.id === activeChatId ? { ...c, messages: fn(c.messages) } : c
    ));
  }

  function updateActiveTitle(title) {
    setChats((prev) => prev.map((c) =>
      c.id === activeChatId ? { ...c, title } : c
    ));
  }

  async function upload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    const fd = new FormData();
    fd.append("file", file); fd.append("track", track); fd.append("namespace", sessionId);
    try {
      const res = await fetch(`${API}/api/upload`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "upload failed");
      setDocs((d) => [...d, data]);
    } catch (err) {
      flash(`Upload failed: ${err.message}`);
    } finally {
      setBusy(false); e.target.value = "";
    }
  }

  async function send() {
    const q = input.trim();
    if (!q || thinking) return;
    if (!docs.length) return flash("Upload a document first.");
    setInput(""); setThinking(true); setLoaderStage(0);

    if (activeChat.title === "New chat") {
      updateActiveTitle(q.slice(0, 40) + (q.length > 40 ? "…" : ""));
    }

    const history = messages.map((m) => ({ role: m.role, content: m.content }));

    updateActiveMessages((msgs) => [
      ...msgs,
      { role: "user", content: q },
      { role: "assistant", content: "", citations: [], chunks: [], meta: null }
    ]);

    try {
      const fd = new FormData();
      fd.append("question", q); fd.append("namespace", sessionId);
      fd.append("doc_id", scope); fd.append("history", JSON.stringify(history));
      const res = await fetch(`${API}/api/chat`, { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let answer = "", citations = [], chunks = [], meta = null, buf = "";

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop();
        for (const p of parts) {
          if (!p.startsWith("data: ")) continue;
          const ev = JSON.parse(p.slice(6));
          if (ev.type === "chunks") {
            citations = ev.citations;
            chunks = ev.chunks;
            setLoaderStage(3);
          }
          else if (ev.type === "token") {
            answer += ev.text;
            updateActiveMessages((msgs) => {
              const next = [...msgs];
              next[next.length - 1] = { role: "assistant", content: answer, citations, chunks, meta };
              return next;
            });
          }
          else if (ev.type === "done") meta = { latency: ev.latency };
          else if (ev.type === "error") throw new Error(ev.message);
        }
      }

      const used = citedIndices(answer);
      updateActiveMessages((msgs) => {
        const next = [...msgs];
        next[next.length - 1] = {
          role: "assistant", content: answer,
          citations: citations.filter((c) => used.has(c.index)),
          chunks: isNoAnswer(answer) ? [] : chunks,
          meta
        };
        return next;
      });
    } catch (err) {
      updateActiveMessages((msgs) => {
        const next = [...msgs];
        next[next.length - 1] = { role: "assistant", content: `⚠️ ${err.message}`, citations: [], chunks: [], meta: null };
        return next;
      });
    } finally {
      setThinking(false);
    }
  }

  useEffect(() => {
    if (!thinking) return;
    const timers = [
      setTimeout(() => setLoaderStage(1), 800),
      setTimeout(() => setLoaderStage(2), 2500),
    ];
    return () => timers.forEach(clearTimeout);
  }, [thinking]);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand"><span className="dot" /> Agentic<b>RAG</b></div>

        <button className="new-chat-btn" onClick={newChat}>＋ New chat</button>
        <div className="chat-list">
          {chats.map((c) => (
            <div key={c.id} className={`chat-item ${c.id === activeChatId ? "active" : ""}`}>
              <span className="chat-title" onClick={() => setActiveChatId(c.id)}>
                {c.title}
              </span>
              <button className="chat-delete" onClick={(e) => { e.stopPropagation(); deleteChat(c.id); }}
                      title="Delete chat">×</button>
            </div>
          ))}
        </div>

        <div className="divider" />

        <div className="panel">
          <label className="panel-label">Ingestion track</label>
          <div className="segmented">
            <button className={track === "text" ? "on" : ""} onClick={() => setTrack("text")}>⚡ Text</button>
            <button className={track === "multimodal" ? "on" : ""} onClick={() => setTrack("multimodal")}>🖼 Image+Table</button>
          </div>

          <label className="dropzone">
            <input type="file" onChange={upload} disabled={busy} hidden />
            {busy ? <span className="pulsing">Parsing · chunking · indexing…</span>
                  : <span>＋ Add a document<small>{track === "text" ? "pdf, docx, pptx, xlsx, csv…" : "pdf with figures & tables"}</small></span>}
          </label>

          {docs.length > 0 && (
            <select value={scope} onChange={(e) => setScope(e.target.value)}>
              <option value="">Search all documents</option>
              {docs.map((d) => <option key={d.doc_id} value={d.doc_id}>{d.doc_name}</option>)}
            </select>
          )}
          {docs.map((d) => (
            <div key={d.doc_id} className="doc">
              <span className="doc-name">{d.doc_name}</span>
              <small>{d.num_pages}p · {d.num_chunks} chunks</small>
            </div>
          ))}
        </div>

        {info && (
          <div className="stack">
            <div><span>embed</span><code>{info.embed_model}</code></div>
            <div><span>generate</span><code>{info.groq_model}</code></div>
            <div><span>rerank</span><code>{info.reranker_model.split("/").pop()}</code></div>
            <div className="stack-flow">vector + BM25 → RRF → rerank → cite</div>
          </div>
        )}
      </aside>

      <main className="chat">
        <header className="hero">
          <h1>Multimodal Agentic <span>RAG</span></h1>
          <p>Hybrid retrieval · cross-encoder rerank · grounded, cited answers</p>
        </header>

        <div className="stream">
          {messages.length === 0 && (
            <div className="empty">
              <div className="empty-glyph">◇</div>
              Upload a document, then ask anything. Every claim comes back with a page-level citation.
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`bubble ${m.role}`}>
              <div className="bubble-body">
                {m.role === "assistant" && !m.content && thinking
                  ? <CubeLoader stage={loaderStage} />
                  : m.content}
              </div>

              {m.citations?.length > 0 && (
                <div className="sources">
                  {m.citations.map((c) => (
                    <span key={c.index} className={`src ${c.rerank_score > 0 ? "strong" : ""}`}>
                      <b>[{c.index}]</b> {c.doc_name} · p.{c.page}
                    </span>
                  ))}
                </div>
              )}

              {m.chunks?.length > 0 && (
                <details className="drawer">
                  <summary>Retrieved context · {m.chunks.length} chunks</summary>
                  {m.chunks.map((c, j) => (
                    <div key={j} className="chunk">
                      <div className="chunk-head">[{j + 1}] {c.metadata.doc_name} · p.{c.metadata.page_number}
                        {c.rerank_score != null && <em> · rerank {c.rerank_score.toFixed(2)}</em>}</div>
                      {c.text.slice(0, 320)}{c.text.length > 320 ? "…" : ""}
                    </div>
                  ))}
                </details>
              )}

              {m.meta && (
                <div className="metrics">
                  {Object.entries(m.meta.latency).map(([k, v]) => (
                    <span key={k} className="metric">{k.replace("_ms", "").replace("_", " ")}<b>{Math.round(v)}ms</b></span>
                  ))}
                </div>
              )}
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <div className="composer">
          <input value={input} onChange={(e) => setInput(e.target.value)}
                 onKeyDown={(e) => e.key === "Enter" && send()}
                 placeholder={docs.length ? "Ask about your documents…" : "Upload a document to begin"} />
          <button onClick={send} disabled={thinking || !input.trim()}>{thinking ? "…" : "↑"}</button>
        </div>
      </main>

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
