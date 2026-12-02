import React, { useEffect, useState } from "react";
import { AlertCircle, Calculator, CheckCircle2, Loader2 } from "lucide-react";
import { fetchFormulas, solveExpression, solveFormula } from "../api";

export default function CalculatorPanel() {
  const [mode, setMode] = useState("formula");
  const [formulas, setFormulas] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [solveFor, setSolveFor] = useState("");
  const [knownValues, setKnownValues] = useState({});
  const [expression, setExpression] = useState("1 / (2 * pi * 1000 * 10e-6)");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetchFormulas()
      .then((list) => {
        setFormulas(list);
        if (list.length > 0) {
          const first = list[0];
          setSelectedId(first.id);
          const vars = Object.keys(first.variables);
          setSolveFor(vars[0]);
          const initVals = {};
          vars.slice(1).forEach((v) => {
            initVals[v] = "1.0";
          });
          setKnownValues(initVals);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  const currentSpec = formulas.find((f) => f.id === selectedId);

  const handleFormulaChange = (newId) => {
    setSelectedId(newId);
    setResult(null);
    setError("");
    const spec = formulas.find((f) => f.id === newId);
    if (spec) {
      const vars = Object.keys(spec.variables);
      setSolveFor(vars[0]);
      const initVals = {};
      vars.slice(1).forEach((v) => {
        initVals[v] = "1.0";
      });
      setKnownValues(initVals);
    }
  };

  const handleSolveForChange = (newVar) => {
    setSolveFor(newVar);
    setResult(null);
    if (currentSpec) {
      const next = { ...knownValues };
      Object.keys(currentSpec.variables).forEach((v) => {
        if (v !== newVar && next[v] === undefined) {
          next[v] = "1.0";
        }
      });
      setKnownValues(next);
    }
  };

  const handleSolveFormula = async (e) => {
    e.preventDefault();
    if (!currentSpec) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const numericPayload = {};
      Object.keys(currentSpec.variables)
        .filter((v) => v !== solveFor)
        .forEach((v) => {
          numericPayload[v] = parseFloat(knownValues[v] ?? "1");
        });
      const data = await solveFormula(selectedId, solveFor, numericPayload);
      setResult({ type: "formula", data });
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSolveExpression = async (e) => {
    e.preventDefault();
    if (!expression.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await solveExpression(expression);
      setResult({ type: "expression", data });
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-5">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-5">
          <div className="flex items-center gap-2.5">
            <Calculator className="w-5 h-5 text-amber-300" />
            <h2 className="text-base font-semibold text-slate-100">
              SymPy Electronics Formula &amp; Equation Solver
            </h2>
          </div>

          <div className="inline-flex rounded-xl bg-slate-950 p-1 border border-slate-800">
            <button
              type="button"
              onClick={() => {
                setMode("formula");
                setResult(null);
                setError("");
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                mode === "formula"
                  ? "bg-amber-500 text-slate-950"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Textbook Formula Solver
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("expression");
                setResult(null);
                setError("");
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                mode === "expression"
                  ? "bg-amber-500 text-slate-950"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Free-form SymPy Expression
            </button>
          </div>
        </div>

        {mode === "formula" && currentSpec && (
          <form onSubmit={handleSolveFormula} className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Select Textbook Formula
                </label>
                <select
                  value={selectedId}
                  onChange={(e) => handleFormulaChange(e.target.value)}
                  className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-amber-400"
                >
                  {formulas.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.name} ({f.display_eq})
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Solve For
                </label>
                <select
                  value={solveFor}
                  onChange={(e) => handleSolveForChange(e.target.value)}
                  className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-amber-400"
                >
                  {Object.entries(currentSpec.variables).map(([varName, desc]) => (
                    <option key={varName} value={varName}>
                      {varName} — {desc}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="rounded-xl bg-sky-500/10 border border-sky-500/25 px-3.5 py-2.5 text-xs text-sky-200">
              <span className="font-semibold">Textbook Source:</span> {currentSpec.source_title},
              p. {currentSpec.source_page} ({currentSpec.source_section})
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {Object.entries(currentSpec.variables)
                .filter(([v]) => v !== solveFor)
                .map(([varName, desc]) => (
                  <div key={varName}>
                    <label className="block text-xs text-slate-300 mb-1">
                      {varName} ({desc})
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={knownValues[varName] ?? ""}
                      onChange={(e) =>
                        setKnownValues((prev) => ({ ...prev, [varName]: e.target.value }))
                      }
                      className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-amber-400"
                    />
                  </div>
                ))}
            </div>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-semibold text-sm px-5 py-2.5 transition"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" />}
              Solve with SymPy
            </button>
          </form>
        )}

        {mode === "expression" && (
          <form onSubmit={handleSolveExpression} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Enter expression or single-variable equation
              </label>
              <input
                type="text"
                value={expression}
                onChange={(e) => setExpression(e.target.value)}
                placeholder="e.g., 1/(2*pi*1000*10e-6) or 12 = I * 4700"
                className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3.5 py-2.5 text-sm font-mono text-slate-100 focus:outline-none focus:border-amber-400"
              />
              <p className="text-[11px] text-slate-400 mt-1.5">
                Examples: <code>1/(2*pi*1000*10e-6)</code> or <code>12 = I * 4700</code>
              </p>
            </div>
            <button
              type="submit"
              disabled={loading || !expression.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-amber-500 hover:bg-amber-400 disabled:opacity-50 text-slate-950 font-semibold text-sm px-5 py-2.5 transition"
            >
              {loading && <Loader2 className="w-4 h-4 animate-spin" />}
              Evaluate with SymPy
            </button>
          </form>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/5 p-5 space-y-3">
          <div className="flex items-center gap-2 text-emerald-300 font-semibold text-sm">
            <CheckCircle2 className="w-4 h-4" />
            {result.type === "formula" ? (
              <span>
                Result: <code>{result.data.solve_for} = {Number(result.data.result).toPrecision(6).replace(/\.?0+$/, "")} {result.data.unit}</code>
              </span>
            ) : (
              <span>
                Numeric Result: <code>{String(result.data.numeric)}</code>
              </span>
            )}
          </div>

          <ul className="space-y-1.5 text-sm text-slate-200">
            {result.data.steps.map((step, i) => (
              <li key={i} className="leading-relaxed">
                {step}
              </li>
            ))}
          </ul>

          {result.type === "formula" && result.data.citation && (
            <p className="text-xs text-slate-400 pt-1 border-t border-slate-800">
              Cited Formula Source: {result.data.citation}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
