/**
 * Main entry point for the RAG web app.
 * Initializes the search worker and wires up the UI.
 */
import type { WorkerResponse, ChunkMetadata } from '@shared/types';

// ── DOM refs ──────────────────────────────────────────────────────────
const statusEl = document.getElementById('status')!;
const queryInput = document.getElementById('query-input') as HTMLInputElement;
const searchBtn = document.getElementById('search-btn') as HTMLButtonElement;
const topkInput = document.getElementById('topk-input') as HTMLInputElement;
const latencyEl = document.getElementById('latency-display')!;
const resultsEl = document.getElementById('results')!;
const transcriptEl = document.getElementById('transcript')!;
const playBtn = document.getElementById('play-btn') as HTMLButtonElement;
const stopBtn = document.getElementById('stop-btn') as HTMLButtonElement;
const speedSelect = document.getElementById('speed-select') as HTMLSelectElement;

// ── Search Worker ─────────────────────────────────────────────────────
const worker = new Worker(
  new URL('./workers/search.worker.ts', import.meta.url),
  { type: 'module' }
);

let isReady = false;
let requestCounter = 0;

function setStatus(text: string, level: 'loading' | 'ready' | 'error') {
  statusEl.textContent = text;
  statusEl.className = `status ${level}`;
}

worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
  const msg = event.data;

  switch (msg.type) {
    case 'progress':
      setStatus(msg.message, 'loading');
      break;

    case 'ready':
      isReady = true;
      setStatus('Ready', 'ready');
      queryInput.disabled = false;
      searchBtn.disabled = false;
      queryInput.focus();
      break;

    case 'results':
      renderResults(msg.results, msg.latency);
      searchBtn.disabled = false;
      queryInput.disabled = false;
      break;

    case 'error':
      setStatus(`Error: ${msg.message}`, 'error');
      searchBtn.disabled = false;
      queryInput.disabled = false;
      console.error('Worker error:', msg.message);
      break;
  }
};

// Determine artifacts URL (works both in dev and production)
const artifactsUrl = `${window.location.origin}/artifacts`;

worker.postMessage({ type: 'init', artifactsUrl });

// ── Search ────────────────────────────────────────────────────────────
function doSearch() {
  const query = queryInput.value.trim();
  if (!query || !isReady) return;

  const topK = parseInt(topkInput.value, 10) || 8;
  const requestId = `req-${++requestCounter}`;

  resultsEl.innerHTML = '<div class="result-card" style="text-align:center;color:var(--text-dim)">Searching...</div>';
  searchBtn.disabled = true;

  worker.postMessage({ type: 'search', query, topK, requestId });
}

searchBtn.addEventListener('click', doSearch);
queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') doSearch();
});

// ── Render Results ────────────────────────────────────────────────────
function renderResults(
  results: WorkerResponse extends { type: 'results' } ? WorkerResponse['results'] : never,
  latency: { embedMs: number; searchMs: number }
) {
  latencyEl.textContent = `embed: ${latency.embedMs}ms | search: ${latency.searchMs}ms`;

  if (results.length === 0) {
    resultsEl.innerHTML = '<div class="result-card" style="color:var(--text-dim)">No results found.</div>';
    return;
  }

  resultsEl.innerHTML = results
    .map(
      (r) => `
    <div class="result-card">
      <div class="result-header">
        <div class="result-meta">
          <span>${r.speaker}</span>
          <span>${r.doc_id}</span>
          <span>${formatTimestamp(r.ts_start)}–${formatTimestamp(r.ts_end)}</span>
        </div>
        <span class="result-score">#${r.rank} · ${r.score.toFixed(4)}</span>
      </div>
      <div class="result-text">${escapeHtml(r.text)}</div>
    </div>`
    )
    .join('');
}

function formatTimestamp(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function escapeHtml(text: string): string {
  const el = document.createElement('span');
  el.textContent = text;
  return el.innerHTML;
}

// ── Simulated Transcript Playback ─────────────────────────────────────
let transcriptData: ChunkMetadata[] = [];
let playbackTimer: ReturnType<typeof setTimeout> | null = null;
let playbackIndex = 0;

// Load metadata for transcript simulation
fetch(`${artifactsUrl}/metadata.json`)
  .then((r) => r.json())
  .then((data: ChunkMetadata[]) => {
    transcriptData = data;
  })
  .catch(() => {
    // Artifacts may not be loaded yet; that's fine
  });

function appendTranscriptLine(chunk: ChunkMetadata) {
  const line = document.createElement('div');
  line.className = 'transcript-line';
  line.innerHTML = `
    <span class="timestamp">${formatTimestamp(chunk.ts_start)}</span>
    <span class="speaker">${escapeHtml(chunk.speaker)}:</span>
    ${escapeHtml(chunk.text)}
  `;
  transcriptEl.appendChild(line);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function playTranscript() {
  if (transcriptData.length === 0) {
    alert('Transcript data not loaded. Ensure artifacts have been built.');
    return;
  }

  playbackIndex = 0;
  transcriptEl.innerHTML = '';
  playBtn.disabled = true;
  stopBtn.disabled = false;

  function next() {
    if (playbackIndex >= transcriptData.length) {
      stopPlayback();
      return;
    }
    appendTranscriptLine(transcriptData[playbackIndex]);
    playbackIndex++;
    const speed = parseInt(speedSelect.value, 10);
    playbackTimer = setTimeout(next, speed);
  }

  next();
}

function stopPlayback() {
  if (playbackTimer) {
    clearTimeout(playbackTimer);
    playbackTimer = null;
  }
  playBtn.disabled = false;
  stopBtn.disabled = true;
}

playBtn.addEventListener('click', playTranscript);
stopBtn.addEventListener('click', stopPlayback);
