const configuredApiBase = new URLSearchParams(window.location.search).get("api");
const API_BASE = configuredApiBase || "http://127.0.0.1:8000";
const strategies = ["keyword", "dense", "hybrid", "reranked"];

const form = document.querySelector("#searchForm");
const queryInput = document.querySelector("#queryInput");
const categoryFilter = document.querySelector("#categoryFilter");
const limitInput = document.querySelector("#limitInput");
const resultsList = document.querySelector("#resultsList");
const resultCount = document.querySelector("#resultCount");
const strategyLabel = document.querySelector("#strategyLabel");
const metricsStrip = document.querySelector("#metricsStrip");
const facetList = document.querySelector("#facetList");
const suggestionsList = document.querySelector("#suggestionsList");
const compareList = document.querySelector("#compareList");
const evaluateBtn = document.querySelector("#evaluateBtn");
const compareBtn = document.querySelector("#compareBtn");

function activeStrategy() {
  return new FormData(form).get("strategy") || "reranked";
}

async function getJson(path, params = {}) {
  const url = new URL(`${API_BASE}${path}`);
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      if (Array.isArray(value)) {
        value.forEach((item) => url.searchParams.append(key, item));
      } else {
        url.searchParams.set(key, value);
      }
    }
  });

  const response = await fetch(url);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `Request failed with ${response.status}`);
  }
  return response.json();
}

function searchParams(strategy = activeStrategy()) {
  return {
    q: queryInput.value.trim(),
    strategy,
    limit: limitInput.value,
    category: categoryFilter.value,
  };
}

async function runSearch(event) {
  event?.preventDefault();
  if (!queryInput.value.trim()) {
    return;
  }

  renderLoading();
  try {
    const payload = await getJson("/search", searchParams());
    renderResults(payload);
    renderFacets(payload.facets);
    await renderSuggestions();
  } catch (error) {
    renderError(error.message);
  }
}

function renderLoading() {
  resultCount.textContent = "Loading";
  resultsList.innerHTML = '<div class="error">Waiting for API response.</div>';
}

function renderResults(payload) {
  resultCount.textContent = `${payload.total_candidates} candidates`;
  strategyLabel.textContent = payload.strategy;
  resultsList.innerHTML = payload.results.map(renderResultCard).join("");
}

function renderResultCard(result) {
  const doc = result.document;
  const score = result.explanation.score_breakdown;
  const tags = doc.tags.map((tag) => `<span class="pill">${escapeHtml(tag)}</span>`).join("");
  const reasons = result.explanation.reasons.map((reason) => `<div class="reason">${escapeHtml(reason)}</div>`).join("");

  return `
    <article class="resultCard">
      <div class="rankBadge">${result.rank}</div>
      <div>
        <h3>${escapeHtml(doc.title)}</h3>
        <p class="snippet">${escapeHtml(doc.body)}</p>
        <div class="meta">
          <span class="pill">${escapeHtml(doc.category)}</span>
          <span class="pill">${escapeHtml(doc.source)}</span>
          <span class="pill">${escapeHtml(doc.published_at)}</span>
          ${tags}
        </div>
        ${reasons}
      </div>
      <div class="scoreStack">
        ${scoreBar("Final", score.final)}
        ${scoreBar("BM25", score.bm25)}
        ${scoreBar("Dense", score.dense)}
        ${scoreBar("Hybrid", score.hybrid)}
        ${scoreBar("Rerank", Math.max(0, score.reranker))}
      </div>
    </article>
  `;
}

function scoreBar(label, value) {
  const normalized = Math.max(0, Math.min(1, Number(value) || 0));
  const percent = Math.round(normalized * 100);
  return `
    <div>
      <div class="scoreLabel"><span>${label}</span><span>${Number(value).toFixed(3)}</span></div>
      <div class="bar"><span style="--value:${percent}%"></span></div>
    </div>
  `;
}

function renderFacets(facets) {
  const categories = Object.entries(facets.category || {});
  if (categoryFilter.options.length <= 1) {
    categories.forEach(([category]) => {
      const option = document.createElement("option");
      option.value = category;
      option.textContent = category;
      categoryFilter.appendChild(option);
    });
  }

  facetList.innerHTML = [
    ...categories.map(([name, count]) => facetRow(name, count)),
    ...Object.entries(facets.source || {}).map(([name, count]) => facetRow(name, count)),
  ].join("");
}

function facetRow(name, count) {
  return `<div class="facet"><span>${escapeHtml(name)}</span><strong>${count}</strong></div>`;
}

async function renderSuggestions() {
  const prefix = queryInput.value.trim().split(/\s+/).pop() || "";
  if (!prefix) {
    suggestionsList.innerHTML = "";
    return;
  }

  const payload = await getJson("/suggest", { prefix, limit: 8 });
  suggestionsList.innerHTML = payload.suggestions
    .map((item) => `<button class="suggestion" type="button" data-suggestion="${escapeHtml(item)}">${escapeHtml(item)}</button>`)
    .join("");
}

async function runEvaluation() {
  metricsStrip.innerHTML = '<div class="metric"><span>Evaluation</span><strong>Running</strong></div>';
  try {
    const payload = await getJson("/evaluate", { strategy: activeStrategy(), k: 10 });
    metricsStrip.innerHTML = Object.entries(payload.metrics)
      .map(([name, value]) => `<div class="metric"><span>${escapeHtml(name)}</span><strong>${Number(value).toFixed(3)}</strong></div>`)
      .join("");
  } catch (error) {
    metricsStrip.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
  }
}

async function compareStrategies() {
  compareList.innerHTML = '<div class="compareItem"><strong>Running</strong></div>';
  try {
    const responses = await Promise.all(strategies.map((strategy) => getJson("/search", searchParams(strategy))));
    compareList.innerHTML = responses
      .map((response) => {
        const top = response.results[0];
        return `
          <div class="compareItem">
            <strong>${escapeHtml(response.strategy)}</strong>
            <span>${top ? escapeHtml(top.document.id) : "No result"} · ${top ? Number(top.score).toFixed(3) : "0.000"}</span>
          </div>
        `;
      })
      .join("");
  } catch (error) {
    compareList.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
  }
}

function renderError(message) {
  resultCount.textContent = "Unavailable";
  resultsList.innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

form.addEventListener("submit", runSearch);
categoryFilter.addEventListener("change", runSearch);
evaluateBtn.addEventListener("click", runEvaluation);
compareBtn.addEventListener("click", compareStrategies);
suggestionsList.addEventListener("click", (event) => {
  const button = event.target.closest("[data-suggestion]");
  if (!button) {
    return;
  }
  const parts = queryInput.value.trim().split(/\s+/);
  parts[parts.length - 1] = button.dataset.suggestion;
  queryInput.value = parts.join(" ");
  runSearch();
});

runSearch();
runEvaluation();
