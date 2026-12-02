const API_BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export function sendChat(query, retrievalMode) {
  return request("/chat", {
    method: "POST",
    body: JSON.stringify({ query, retrieval_mode: retrievalMode }),
  });
}

export function fetchFormulas() {
  return request("/formulas");
}

export function solveFormula(formulaId, solveFor, knownValues) {
  return request("/calculate/formula", {
    method: "POST",
    body: JSON.stringify({
      formula_id: formulaId,
      solve_for: solveFor,
      known_values: knownValues,
    }),
  });
}

export function solveExpression(expression) {
  return request("/calculate/expression", {
    method: "POST",
    body: JSON.stringify({ expression }),
  });
}

export function fetchEvaluation() {
  return request("/evaluate");
}

export function runEvaluation() {
  return request("/evaluate/run", { method: "POST" });
}
