#!/usr/bin/env tsx
/**
 * Basic retrieval correctness test.
 *
 * Verifies that the indexer + search pipeline returns semantically
 * relevant results for known queries against the sample dataset.
 *
 * Run: cd indexer-node && npm test
 * (Requires artifacts to have been built first)
 */
import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ARTIFACTS_DIR = path.resolve(__dirname, '../artifacts');

// ── Helpers ───────────────────────────────────────────────────────────

interface ChunkMetadata {
  id: string;
  doc_id: string;
  ts_start: number;
  ts_end: number;
  speaker: string;
  text: string;
  charCount: number;
}

interface IndexConfig {
  model: string;
  dim: number;
  space: string;
  numElements: number;
}

function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function bruteForceSearch(
  queryVec: Float32Array,
  embeddings: Float32Array,
  dim: number,
  topK: number
): { index: number; score: number }[] {
  const numVectors = embeddings.length / dim;
  const scores: { index: number; score: number }[] = [];

  for (let i = 0; i < numVectors; i++) {
    const vec = embeddings.subarray(i * dim, (i + 1) * dim);
    scores.push({ index: i, score: dot(queryVec, vec) });
  }

  scores.sort((a, b) => b.score - a.score);
  return scores.slice(0, topK);
}

// ── Test runner ───────────────────────────────────────────────────────

let passed = 0;
let failed = 0;

function assert(condition: boolean, message: string) {
  if (condition) {
    console.log(`  ✓ ${message}`);
    passed++;
  } else {
    console.error(`  ✗ ${message}`);
    failed++;
  }
}

async function main() {
  console.log('=== RAG Retrieval Tests ===\n');

  // ── Check artifacts exist ────────────────────────────────────────
  console.log('1. Checking artifacts...');
  const requiredFiles = ['config.json', 'metadata.json', 'embeddings.bin', 'hnsw.index'];

  for (const file of requiredFiles) {
    const p = path.join(ARTIFACTS_DIR, file);
    assert(existsSync(p), `${file} exists`);
  }

  if (failed > 0) {
    console.error('\nArtifacts missing. Run the indexer first: cd indexer-node && npm run build-index');
    process.exit(1);
  }

  // ── Load artifacts ───────────────────────────────────────────────
  console.log('\n2. Loading artifacts...');

  const config: IndexConfig = JSON.parse(readFileSync(path.join(ARTIFACTS_DIR, 'config.json'), 'utf-8'));
  const metadata: ChunkMetadata[] = JSON.parse(readFileSync(path.join(ARTIFACTS_DIR, 'metadata.json'), 'utf-8'));
  const embBuffer = readFileSync(path.join(ARTIFACTS_DIR, 'embeddings.bin'));
  const embeddings = new Float32Array(embBuffer.buffer, embBuffer.byteOffset, embBuffer.byteLength / 4);

  assert(config.dim === 384, `Dimension is 384 (got ${config.dim})`);
  assert(metadata.length === 40, `40 metadata entries (got ${metadata.length})`);
  assert(embeddings.length === metadata.length * config.dim, `Embeddings buffer size matches`);

  // ── Verify embedding normalization ───────────────────────────────
  console.log('\n3. Checking embedding normalization...');

  for (let i = 0; i < Math.min(5, metadata.length); i++) {
    const vec = embeddings.subarray(i * config.dim, (i + 1) * config.dim);
    const norm = Math.sqrt(dot(vec, vec));
    assert(Math.abs(norm - 1.0) < 0.01, `Vector ${i} is unit-normalized (norm=${norm.toFixed(4)})`);
  }

  // ── Compute query embeddings and test retrieval ──────────────────
  console.log('\n4. Testing retrieval with embeddings model...');

  // Dynamically import the embedder
  const { initEmbedder, embedTexts } = await import('../indexer-node/src/embed.js');
  await initEmbedder(config.model);

  // Test queries with expected topic matches
  const testCases: { query: string; expectedKeywords: string[]; description: string }[] = [
    {
      query: 'How do we handle user authentication and login?',
      expectedKeywords: ['OAuth', 'JWT', 'authentication', 'session', 'token', 'login', 'two-factor'],
      description: 'Auth query returns auth-related chunks',
    },
    {
      query: 'What database technology should we use?',
      expectedKeywords: ['PostgreSQL', 'database', 'schema', 'SQL', 'migration', 'replica', 'query'],
      description: 'Database query returns DB-related chunks',
    },
    {
      query: 'How will we deploy the application to production?',
      expectedKeywords: ['Docker', 'Kubernetes', 'deploy', 'CI/CD', 'container', 'Terraform', 'blue-green'],
      description: 'Deployment query returns infra-related chunks',
    },
  ];

  for (const tc of testCases) {
    const [queryEmb] = await embedTexts([tc.query]);

    // Verify query embedding is normalized
    const qnorm = Math.sqrt(dot(queryEmb, queryEmb));
    assert(Math.abs(qnorm - 1.0) < 0.01, `Query embedding is normalized (norm=${qnorm.toFixed(4)})`);

    // Search
    const results = bruteForceSearch(queryEmb, embeddings, config.dim, 5);

    // Check that at least 3 of top 5 contain expected keywords
    let matchCount = 0;
    for (const r of results) {
      const text = metadata[r.index].text.toLowerCase();
      const hasMatch = tc.expectedKeywords.some((kw) => text.toLowerCase().includes(kw.toLowerCase()));
      if (hasMatch) matchCount++;
    }

    assert(matchCount >= 3, `${tc.description}: ${matchCount}/5 top results match (need ≥3)`);

    // Log top 3 for inspection
    console.log(`    Query: "${tc.query}"`);
    for (let i = 0; i < 3; i++) {
      const r = results[i];
      const m = metadata[r.index];
      console.log(`      #${i + 1} (${r.score.toFixed(4)}) [${m.speaker}]: ${m.text.slice(0, 80)}...`);
    }
    console.log();
  }

  // ── Summary ──────────────────────────────────────────────────────
  console.log('─'.repeat(50));
  console.log(`Results: ${passed} passed, ${failed} failed`);

  if (failed > 0) {
    process.exit(1);
  } else {
    console.log('All tests passed!');
  }
}

main().catch((err) => {
  console.error('Test error:', err);
  process.exit(1);
});
