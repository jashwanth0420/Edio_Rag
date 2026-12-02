import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

function normalizeLatex(text) {
  if (!text) return "";
  return text
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, expr) => `$$${expr}$$`)
    .replace(/\\\(([\s\S]*?)\\\)/g, (_, expr) => `$${expr}$`);
}
import {
  AlertCircle,
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  Loader2,
  Send,
  Sparkles,
  User,
} from "lucide-react";

function SourceCard({ source, index, defaultExpanded }) {
  const [expanded, setExpanded] = useState(defaultExpanded);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 overflow-hidden transition-colors hover:border-slate-700">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-start justify-between gap-2 px-3.5 py-3 text-left"
      >
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-amber-500/15 text-amber-300 text-xs font-semibold">
              {index}
            </span>
            <span className="text-sm font-medium text-slate-100 truncate">
              {source.short_title}
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-sky-300 font-medium">
              PDF p. {source.page}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1 truncate">{source.section}</p>
        </div>
        <span className="text-slate-400 shrink-0 mt-0.5">
          {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </span>
      </button>

      {expanded && (
        <div className="px-3.5 pb-3 pt-1 border-t border-slate-800/80 space-y-2">
          <div className="flex flex-wrap gap-1.5 text-[11px] text-slate-400">
            <span className="px-2 py-0.5 rounded bg-slate-800/80">
              {source.document}
            </span>
            {source.rerank_score !== null && source.rerank_score !== undefined && (
              <span className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300">
                Rerank: {Number(source.rerank_score).toFixed(2)}
              </span>
            )}
            {source.vector_rank !== null && source.vector_rank !== undefined && (
              <span className="px-2 py-0.5 rounded bg-slate-800/80">
                Vec #{source.vector_rank}
              </span>
            )}
            {source.bm25_rank !== null && source.bm25_rank !== undefined && (
              <span className="px-2 py-0.5 rounded bg-slate-800/80">
                BM25 #{source.bm25_rank}
              </span>
            )}
          </div>
          <p className="text-xs leading-relaxed text-slate-300 whitespace-pre-wrap">
            {source.text}
          </p>
        </div>
      )}
    </div>
  );
}

export default function ChatPanel({
  messages,
  latestSources,
  loading,
  error,
  onSend,
  sampleQuestions,
}) {
  const [input, setInput] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || loading) return;
    setInput("");
    onSend(q);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 h-full">
      {/* Left: Chat Conversation */}
      <div className="lg:col-span-7 flex flex-col rounded-2xl border border-slate-800 bg-slate-900/50 overflow-hidden min-h-[540px] max-h-[calc(100vh-12rem)]">
        <div className="flex-1 overflow-y-auto p-4 sm:p-5 space-y-4">
          {messages.length === 0 && !loading && (
            <div className="flex flex-col items-center justify-center text-center py-10 px-4">
              <div className="w-12 h-12 rounded-2xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center mb-3">
                <Sparkles className="w-6 h-6 text-amber-300" />
              </div>
              <h3 className="text-base font-semibold text-slate-100">
                Ask any Electronics Question
              </h3>
              <p className="text-sm text-slate-400 max-w-md mt-1">
                Answers are strictly grounded in James M. Fiore&apos;s textbooks and the
                Electronics Reference Pack, with PDF page citations and SymPy numerical steps.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mt-5 w-full max-w-xl">
                {sampleQuestions.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => onSend(q)}
                    className="text-left text-xs p-3 rounded-xl border border-slate-800 bg-slate-900 hover:bg-slate-800/80 hover:border-amber-500/40 text-slate-300 transition"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div
              key={idx}
              className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
            >
              {msg.role === "assistant" && (
                <div className="w-8 h-8 rounded-xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center shrink-0 mt-0.5">
                  <Bot className="w-4 h-4 text-amber-300" />
                </div>
              )}

              <div
                className={`max-w-[88%] rounded-2xl px-4 py-3 ${
                  msg.role === "user"
                    ? "bg-sky-600/90 text-white text-sm"
                    : "bg-slate-900 border border-slate-800 text-slate-100"
                }`}
              >
                {msg.role === "user" ? (
                  <p className="text-sm leading-relaxed">{msg.content}</p>
                ) : (
                  <>
                    <div className="markdown-body">
                      <ReactMarkdown
                        remarkPlugins={[remarkMath]}
                        rehypePlugins={[rehypeKatex]}
                      >
                        {normalizeLatex(msg.content)}
                      </ReactMarkdown>
                    </div>
                    {msg.meta && (
                      <div className="mt-2.5 pt-2 border-t border-slate-800/80 text-[11px] text-slate-400 flex flex-wrap gap-2">
                        <span>{msg.meta}</span>
                      </div>
                    )}
                  </>
                )}
              </div>

              {msg.role === "user" && (
                <div className="w-8 h-8 rounded-xl bg-sky-500/15 border border-sky-500/30 flex items-center justify-center shrink-0 mt-0.5">
                  <User className="w-4 h-4 text-sky-300" />
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center shrink-0">
                <Loader2 className="w-4 h-4 text-amber-300 animate-spin" />
              </div>
              <div className="rounded-2xl bg-slate-900 border border-slate-800 px-4 py-2.5 text-sm text-slate-300">
                Searching textbooks and verifying calculations...
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
              <span>{error}</span>
            </div>
          )}
          <div ref={endRef} />
        </div>

        {/* Chat Input */}
        <form
          onSubmit={handleSubmit}
          className="p-3 border-t border-slate-800 bg-slate-950/70 flex items-center gap-2"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask an electronics question or numerical problem..."
            disabled={loading}
            className="flex-1 rounded-xl bg-slate-900 border border-slate-700/80 px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-amber-400"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 font-semibold text-sm px-4 py-2.5 transition"
          >
            <Send className="w-4 h-4" />
            <span className="hidden sm:inline">Send</span>
          </button>
        </form>
      </div>

      {/* Right: Verified Textbook Sources Panel */}
      <div className="lg:col-span-5 flex flex-col rounded-2xl border border-slate-800 bg-slate-900/50 p-4 max-h-[calc(100vh-12rem)] overflow-y-auto">
        <div className="flex items-center gap-2 mb-3">
          <BookOpen className="w-4 h-4 text-amber-300" />
          <h2 className="text-sm font-semibold text-slate-100">
            Verified Textbook Sources (Top 5)
          </h2>
        </div>

        {latestSources.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 p-5 text-center text-xs text-slate-400 my-auto">
            Ask a question to inspect the retrieved textbook passages, PDF page numbers,
            and retrieval/rerank scores.
          </div>
        ) : (
          <div className="space-y-2.5">
            {latestSources.map((src, i) => (
              <SourceCard
                key={`${src.chunk_id}-${i}`}
                source={src}
                index={i + 1}
                defaultExpanded={i < 2}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
