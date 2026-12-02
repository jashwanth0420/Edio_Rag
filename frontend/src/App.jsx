import React, { useEffect, useState } from "react";
import {
  BarChart3,
  Calculator,
  History,
  MessageSquare,
  Plus,
  Settings2,
  Trash2,
  Zap,
} from "lucide-react";
import { sendChat } from "./api";
import ChatPanel from "./components/ChatPanel";
import CalculatorPanel from "./components/CalculatorPanel";
import EvaluationPanel from "./components/EvaluationPanel";

const STORAGE_KEY = "electronics_assistant_sessions_v1";

const SAMPLE_QUESTIONS = [
  "What are the ideal operational amplifier assumptions with negative feedback?",
  "How does a Zener diode regulate voltage in reverse breakdown?",
  "Find output voltage for voltage divider Vin=12V, R1=2k, R2=4k",
  "What is the capital of France?",
];

function createEmptySession() {
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    title: "New Chat",
    messages: [],
    latestSources: [],
    updatedAt: Date.now(),
  };
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed;
      }
    }
  } catch {
    // ignore corrupted storage
  }
  return [createEmptySession()];
}

export default function App() {
  const [activeTab, setActiveTab] = useState("chat");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [sessions, setSessions] = useState(loadSessions);
  const [activeSessionId, setActiveSessionId] = useState(() => loadSessions()[0].id);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch {
      // ignore storage quota errors
    }
  }, [sessions]);

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) || sessions[0];

  const handleNewChat = () => {
    const fresh = createEmptySession();
    setSessions((prev) => [fresh, ...prev]);
    setActiveSessionId(fresh.id);
    setActiveTab("chat");
    setError("");
  };

  const handleSelectSession = (id) => {
    setActiveSessionId(id);
    setActiveTab("chat");
    setError("");
  };

  const handleDeleteSession = (e, id) => {
    e.stopPropagation();
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptySession();
        setActiveSessionId(fresh.id);
        return [fresh];
      }
      if (id === activeSessionId) {
        setActiveSessionId(remaining[0].id);
      }
      return remaining;
    });
  };

  const handleSend = async (query) => {
    const targetId = activeSession.id;
    setActiveTab("chat");
    setError("");

    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetId
          ? {
              ...s,
              title: s.messages.length === 0 ? query : s.title,
              messages: [...s.messages, { role: "user", content: query }],
              updatedAt: Date.now(),
            }
          : s
      )
    );

    setLoading(true);
    try {
      const res = await sendChat(query, retrievalMode);
      const nextSources = res.used_fallback ? [] : res.sources || [];
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                latestSources: nextSources,
                messages: [
                  ...s.messages,
                  {
                    role: "assistant",
                    content: res.answer,
                    meta: `Mode: ${res.retrieval_mode} · Generator: ${res.provider}`,
                  },
                ],
                updatedAt: Date.now(),
              }
            : s
        )
      );
    } catch (err) {
      setError(err.message || "Failed to reach backend API.");
    } finally {
      setLoading(false);
    }
  };

  const nonEmptySessions = sessions.filter((s) => s.messages.length > 0);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-72 shrink-0 border-b lg:border-b-0 lg:border-r border-slate-800 bg-slate-900/40 p-4 flex flex-col gap-5">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center">
            <Zap className="w-5 h-5 text-amber-300" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-slate-100 leading-tight">
              Electronics Book Assistant
            </h1>
            <p className="text-[11px] text-slate-400">Fiore + Reference Pack RAG</p>
          </div>
        </div>

        {/* Retrieval Pipeline Selector */}
        <div className="space-y-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-300 uppercase tracking-wider">
            <Settings2 className="w-3.5 h-3.5 text-amber-300" />
            Retrieval Pipeline
          </div>
          <div className="space-y-1.5">
            <label className="flex items-center gap-2.5 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2 cursor-pointer hover:border-slate-700">
              <input
                type="radio"
                name="retrievalMode"
                value="hybrid"
                checked={retrievalMode === "hybrid"}
                onChange={() => setRetrievalMode("hybrid")}
                className="accent-amber-400"
              />
              <span className="text-xs text-slate-200">Hybrid (Vector + BM25 + Rerank)</span>
            </label>
            <label className="flex items-center gap-2.5 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2 cursor-pointer hover:border-slate-700">
              <input
                type="radio"
                name="retrievalMode"
                value="vector"
                checked={retrievalMode === "vector"}
                onChange={() => setRetrievalMode("vector")}
                className="accent-amber-400"
              />
              <span className="text-xs text-slate-200">Vector-Only (Baseline)</span>
            </label>
          </div>
        </div>

        {/* Chat History */}
        <div className="flex-1 flex flex-col min-h-0 space-y-2">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-300 uppercase tracking-wider">
              <History className="w-3.5 h-3.5 text-amber-300" />
              Chat History
            </div>
            <button
              type="button"
              onClick={handleNewChat}
              disabled={loading}
              className="inline-flex items-center gap-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 px-2 py-1 text-[11px] font-medium text-amber-300 transition disabled:opacity-50"
            >
              <Plus className="w-3 h-3" />
              New Chat
            </button>
          </div>

          <div className="flex-1 overflow-y-auto space-y-1.5 pr-0.5 max-h-64 lg:max-h-none">
            {nonEmptySessions.length === 0 ? (
              <p className="text-xs text-slate-500 px-2 py-3 rounded-xl border border-dashed border-slate-800 text-center">
                No previous chats yet. Ask a question to start.
              </p>
            ) : (
              nonEmptySessions.map((s) => {
                const isActive = s.id === activeSession.id;
                return (
                  <div
                    key={s.id}
                    onClick={() => handleSelectSession(s.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") handleSelectSession(s.id);
                    }}
                    className={`group flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs cursor-pointer transition ${
                      isActive
                        ? "border-amber-500/40 bg-amber-500/10 text-slate-100"
                        : "border-slate-800 bg-slate-900/60 hover:bg-slate-800/80 text-slate-300"
                    }`}
                  >
                    <span className="truncate">{s.title}</span>
                    <button
                      type="button"
                      onClick={(e) => handleDeleteSession(e, s.id)}
                      title="Delete chat"
                      className="opacity-0 group-hover:opacity-100 text-slate-400 hover:text-rose-400 shrink-0 transition"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 p-4 sm:p-6 gap-4">
        <header className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-800">
          <nav className="inline-flex rounded-xl bg-slate-900 p-1 border border-slate-800">
            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                activeTab === "chat"
                  ? "bg-amber-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" />
              Book Chat &amp; Sources
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("calc")}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                activeTab === "calc"
                  ? "bg-amber-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <Calculator className="w-3.5 h-3.5" />
              SymPy Calculator
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("eval")}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                activeTab === "eval"
                  ? "bg-amber-500 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" />
              Retrieval Evaluation
            </button>
          </nav>

          <span className="text-xs text-slate-400 hidden sm:inline">
            FAISS + BM25 + Cross-Encoder + SymPy + Gemini
          </span>
        </header>

        <div className="flex-1 min-h-0">
          {activeTab === "chat" && (
            <ChatPanel
              messages={activeSession.messages}
              latestSources={activeSession.latestSources}
              loading={loading}
              error={error}
              onSend={handleSend}
              sampleQuestions={SAMPLE_QUESTIONS}
            />
          )}
          {activeTab === "calc" && <CalculatorPanel />}
          {activeTab === "eval" && <EvaluationPanel />}
        </div>
      </main>
    </div>
  );
}
