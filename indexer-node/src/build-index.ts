import { createRequire } from 'node:module';
import { writeFileSync } from 'node:fs';
import path from 'node:path';

const require = createRequire(import.meta.url);
const { HierarchicalNSW } = require('hnswlib-node') as typeof import('hnswlib-node');
interface IndexConfig {
  model: string;
  dim: number;
  space: 'cosine' | 'l2' | 'ip';
  efConstruction: number;
  M: number;
  numElements: number;
  maxChars: number;
  createdAt: string;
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

interface BuildIndexParams {
  embeddings: Float32Array[];
  metadata: ChunkMetadata[];
  outDir: string;
  dim: number;
  space: 'cosine' | 'l2' | 'ip';
  efConstruction: number;
  M: number;
  model: string;
  maxChars: number;
}

/**
 * Build an HNSW index from pre-computed embeddings and write artifacts to disk.
 *
 * Artifacts written:
 *   - hnsw.index    (binary index file, loadable by hnswlib-node and hnswlib-wasm)
 *   - embeddings.bin (contiguous Float32 buffer, row-major)
 *   - metadata.json  (array aligned with embedding rows)
 *   - config.json    (index parameters for the browser runtime)
 */
export async function buildAndExportIndex(params: BuildIndexParams): Promise<void> {
  const {
    embeddings,
    metadata,
    outDir,
    dim,
    space,
    efConstruction,
    M,
    model,
    maxChars,
  } = params;

  const numElements = embeddings.length;
  console.log(`Building HNSW index: ${numElements} vectors, dim=${dim}, M=${M}, efConstruction=${efConstruction}`);

  // --- Build HNSW index ---
  const index = new HierarchicalNSW(space, dim);
  index.initIndex(numElements, M, efConstruction);

  for (let i = 0; i < numElements; i++) {
    index.addPoint(Array.from(embeddings[i]), i);
  }

  // Set ef for search (higher = more accurate but slower)
  index.setEf(Math.max(efConstruction, 100));

  const indexPath = path.join(outDir, 'hnsw.index');
  index.writeIndex(indexPath);
  console.log(`  Written: ${indexPath}`);

  // --- Write contiguous embeddings buffer ---
  const totalFloats = numElements * dim;
  const contiguous = new Float32Array(totalFloats);
  for (let i = 0; i < numElements; i++) {
    contiguous.set(embeddings[i], i * dim);
  }
  const embPath = path.join(outDir, 'embeddings.bin');
  writeFileSync(embPath, Buffer.from(contiguous.buffer));
  console.log(`  Written: ${embPath} (${(contiguous.byteLength / 1024).toFixed(1)} KB)`);

  // --- Write metadata ---
  const metaPath = path.join(outDir, 'metadata.json');
  writeFileSync(metaPath, JSON.stringify(metadata, null, 2));
  console.log(`  Written: ${metaPath}`);

  // --- Write config ---
  const config: IndexConfig = {
    model,
    dim,
    space,
    efConstruction,
    M,
    numElements,
    maxChars,
    createdAt: new Date().toISOString(),
  };
  const configPath = path.join(outDir, 'config.json');
  writeFileSync(configPath, JSON.stringify(config, null, 2));
  console.log(`  Written: ${configPath}`);

  console.log('Index build complete.');
}
