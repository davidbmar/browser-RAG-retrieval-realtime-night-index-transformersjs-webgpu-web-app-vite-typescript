import { pipeline, type FeatureExtractionPipeline } from '@xenova/transformers';

let extractor: FeatureExtractionPipeline | null = null;

/** Initialize the embedding model (downloads on first run, then cached) */
export async function initEmbedder(modelName: string): Promise<void> {
  console.log(`Loading embedding model: ${modelName} ...`);
  extractor = await pipeline('feature-extraction', modelName, {
    // @ts-expect-error quantized option
    quantized: true,
  });
  console.log('Model loaded.');
}

/**
 * Generate embeddings for an array of texts.
 * Returns Float32Array[] where each element has `dim` values.
 * Embeddings are L2-normalized for cosine similarity.
 */
export async function embedTexts(
  texts: string[],
  batchSize = 32
): Promise<Float32Array[]> {
  if (!extractor) throw new Error('Embedder not initialized. Call initEmbedder first.');

  const allEmbeddings: Float32Array[] = [];

  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize);
    const output = await extractor(batch, {
      pooling: 'mean',
      normalize: true,
    });

    // output.data is a flat Float32Array; reshape into per-text vectors
    const dim = output.dims[output.dims.length - 1];
    const flat = output.data as Float32Array;

    for (let j = 0; j < batch.length; j++) {
      const vec = new Float32Array(dim);
      vec.set(flat.subarray(j * dim, (j + 1) * dim));
      allEmbeddings.push(vec);
    }

    if (texts.length > batchSize) {
      console.log(`  Embedded ${Math.min(i + batchSize, texts.length)} / ${texts.length}`);
    }
  }

  return allEmbeddings;
}

/** Get the dimensionality of the loaded model by running a test inference */
export async function getDimension(): Promise<number> {
  if (!extractor) throw new Error('Embedder not initialized.');
  const output = await extractor('test', { pooling: 'mean', normalize: true });
  return output.dims[output.dims.length - 1];
}
