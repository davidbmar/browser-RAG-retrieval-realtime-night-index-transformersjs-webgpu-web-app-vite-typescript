#!/usr/bin/env node
import { readFileSync, readdirSync, mkdirSync, existsSync } from 'node:fs';
import path from 'node:path';
import { validateChunk, chunkToMetadata } from './validate.js';
import { initEmbedder, embedTexts, getDimension } from './embed.js';
import { buildAndExportIndex } from './build-index.js';

// Shared constants (inlined to avoid cross-package import issues with tsx)
const DEFAULT_MODEL = 'Xenova/all-MiniLM-L6-v2';
const DEFAULT_DIM = 384;
const DEFAULT_SPACE = 'cosine' as const;
const DEFAULT_EF_CONSTRUCTION = 200;
const DEFAULT_M = 16;
const DEFAULT_MAX_CHARS = 1200;

interface TranscriptChunk {
  id: string;
  text: string;
  doc_id: string;
  ts_start: number;
  ts_end: number;
  speaker: string;
}

interface ChunkMetadata {
  id: string;
  doc_id: string;
  ts_start: number;
  ts_end: number;
  speaker: string;
  text: string;
  charCount: number;
}

// ── Arg parsing (minimal, no deps) ──────────────────────────────────
function parseArgs(argv: string[]): Record<string, string> {
  const args: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const key = argv[i].slice(2);
      const val = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : 'true';
      args[key] = val;
      if (val !== 'true') i++;
    }
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));

  const inputDir = args['input'] || './data';
  const outDir = args['out'] || './artifacts';
  const model = args['model'] || DEFAULT_MODEL;
  const dim = parseInt(args['dim'] || String(DEFAULT_DIM), 10);
  const maxChars = parseInt(args['max-chars'] || String(DEFAULT_MAX_CHARS), 10);
  const efConstruction = parseInt(args['ef-construction'] || String(DEFAULT_EF_CONSTRUCTION), 10);
  const M_param = parseInt(args['M'] || String(DEFAULT_M), 10);

  console.log('=== RAG Index Builder ===');
  console.log(`  Input:          ${path.resolve(inputDir)}`);
  console.log(`  Output:         ${path.resolve(outDir)}`);
  console.log(`  Model:          ${model}`);
  console.log(`  Dimensions:     ${dim}`);
  console.log(`  Max chars:      ${maxChars}`);
  console.log(`  efConstruction: ${efConstruction}`);
  console.log(`  M:              ${M_param}`);
  console.log();

  // ── 1. Read JSONL files ──────────────────────────────────────────
  if (!existsSync(inputDir)) {
    console.error(`Input directory not found: ${inputDir}`);
    process.exit(1);
  }

  const files = readdirSync(inputDir).filter((f) => f.endsWith('.jsonl'));
  if (files.length === 0) {
    console.error(`No .jsonl files found in ${inputDir}`);
    process.exit(1);
  }

  const chunks: TranscriptChunk[] = [];
  const allWarnings: string[] = [];

  for (const file of files) {
    const content = readFileSync(path.join(inputDir, file), 'utf-8');
    const lines = content.split('\n').filter((l) => l.trim());

    for (const line of lines) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch {
        allWarnings.push(`Skipping invalid JSON in ${file}: ${line.slice(0, 80)}`);
        continue;
      }

      const result = validateChunk(parsed, maxChars);
      if (result) {
        chunks.push(result.chunk);
        allWarnings.push(...result.warnings);
      } else {
        allWarnings.push(`Skipping invalid chunk in ${file}: ${JSON.stringify(parsed).slice(0, 80)}`);
      }
    }
  }

  if (allWarnings.length > 0) {
    console.log(`Warnings (${allWarnings.length}):`);
    allWarnings.forEach((w) => console.log(`  ⚠ ${w}`));
    console.log();
  }

  console.log(`Loaded ${chunks.length} valid chunks from ${files.length} file(s).`);

  if (chunks.length === 0) {
    console.error('No valid chunks found. Exiting.');
    process.exit(1);
  }

  // ── 2. Generate embeddings ───────────────────────────────────────
  await initEmbedder(model);
  const actualDim = await getDimension();
  if (actualDim !== dim) {
    console.warn(`Warning: model dimension (${actualDim}) differs from --dim (${dim}). Using model dimension.`);
  }

  const texts = chunks.map((c) => c.text);
  console.log(`\nGenerating embeddings for ${texts.length} chunks...`);
  const t0 = performance.now();
  const embeddings = await embedTexts(texts);
  const embedTime = performance.now() - t0;
  console.log(`Embeddings generated in ${(embedTime / 1000).toFixed(1)}s`);

  // ── 3. Build index and export ────────────────────────────────────
  const metadata: ChunkMetadata[] = chunks.map(chunkToMetadata);

  if (!existsSync(outDir)) {
    mkdirSync(outDir, { recursive: true });
  }

  await buildAndExportIndex({
    embeddings,
    metadata,
    outDir,
    dim: actualDim,
    space: DEFAULT_SPACE,
    efConstruction,
    M: M_param,
    model,
    maxChars,
  });

  console.log(`\nDone! Artifacts written to ${path.resolve(outDir)}`);
}

main().catch((err) => {
  console.error('Fatal error:', err);
  process.exit(1);
});
