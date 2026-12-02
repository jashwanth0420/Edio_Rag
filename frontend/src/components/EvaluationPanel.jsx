import React, { useEffect, useState } from "react";
import { AlertCircle, BarChart3, CheckCircle2, Loader2, RefreshCw, XCircle } from "lucide-react";
import { fetchEvaluation, runEvaluation } from "../api";

export default function EvaluationPanel() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetchEvaluation()
      .then((res) => setData(res))
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  const handleRerun = async () => {
    setRunning(true);
    setError("");
    try {
      const res = await runEvaluation();
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-16 text-slate-300 gap-2 text-sm">
        <Loader2 className="w-5 h-5 animate-spin text-amber-300" />
        Loading evaluation benchmark...
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <BarChart3 className="w-5 h-5 text-amber-300" />
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Vector-Only vs Hybrid + Rerank (15 Questions)
            </h2>
            <p className="text-xs text-slate-400">
              Top-5 Hit Rate and Mean Reciprocal Rank (MRR@5) across all 3 textbook PDFs
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={handleRerun}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 hover:bg-slate-800 disabled:opacity-50 px-3.5 py-2 text-xs font-medium text-slate-200 transition"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${running ? "animate-spin text-amber-300" : ""}`} />
          {running ? "Running Benchmark..." : "Re-run 15-Question Benchmark"}
        </button>
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {data && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <p className="text-xs text-slate-400">Vector-Only Top-5 Hit Rate</p>
              <p className="text-2xl font-bold text-slate-100 mt-1">
                {data.vector_only.top5_hit_rate}%
              </p>
              <p className="text-xs text-slate-400 mt-1">
                {data.vector_only.top5_hits} / {data.num_questions} hits
              </p>
            </div>

            <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/5 p-4">
              <p className="text-xs text-emerald-300/90">Hybrid + Rerank Top-5 Hit Rate</p>
              <p className="text-2xl font-bold text-emerald-300 mt-1">
                {data.hybrid_rerank.top5_hit_rate}%
              </p>
              <p className="text-xs text-emerald-300/80 mt-1">
                {data.hybrid_rerank.top5_hits} / {data.num_questions} hits
              </p>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <p className="text-xs text-slate-400">Vector-Only MRR@5</p>
              <p className="text-2xl font-bold text-slate-100 mt-1">
                {data.vector_only.mrr_at_5}
              </p>
              <p className="text-xs text-slate-500 mt-1">Baseline dense retrieval</p>
            </div>

            <div className="rounded-2xl border border-amber-500/30 bg-amber-500/5 p-4">
              <p className="text-xs text-amber-300/90">Hybrid + Rerank MRR@5</p>
              <p className="text-2xl font-bold text-amber-300 mt-1">
                {data.hybrid_rerank.mrr_at_5}
              </p>
              <p className="text-xs text-amber-300/80 mt-1">Weighted RRF + CrossEncoder</p>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-3.5 py-3 font-medium">ID</th>
                    <th className="px-3.5 py-3 font-medium">Topic</th>
                    <th className="px-3.5 py-3 font-medium">Vector Hit</th>
                    <th className="px-3.5 py-3 font-medium">Vector MRR</th>
                    <th className="px-3.5 py-3 font-medium">Hybrid Hit</th>
                    <th className="px-3.5 py-3 font-medium">Hybrid MRR</th>
                    <th className="px-3.5 py-3 font-medium">Hybrid Top-3 Sources</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {data.details.map((row) => (
                    <tr key={row.qid} className="hover:bg-slate-900/80">
                      <td className="px-3.5 py-2.5 font-mono text-slate-300">{row.qid}</td>
                      <td className="px-3.5 py-2.5 font-medium text-slate-100">{row.topic}</td>
                      <td className="px-3.5 py-2.5">
                        {row.vector_hit ? (
                          <span className="inline-flex items-center gap-1 text-emerald-300">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Hit
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-400">
                            <XCircle className="w-3.5 h-3.5" /> Miss
                          </span>
                        )}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono text-slate-300">{row.vector_mrr}</td>
                      <td className="px-3.5 py-2.5">
                        {row.hybrid_hit ? (
                          <span className="inline-flex items-center gap-1 text-emerald-300">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Hit
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-400">
                            <XCircle className="w-3.5 h-3.5" /> Miss
                          </span>
                        )}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono text-amber-300">{row.hybrid_mrr}</td>
                      <td className="px-3.5 py-2.5 text-slate-400">
                        {row.hybrid_top3.join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
