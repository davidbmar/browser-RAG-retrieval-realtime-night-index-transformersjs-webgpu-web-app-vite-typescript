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

/** Normalize whitespace: collapse runs, trim */
function normalizeText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

/** Validate a raw JSONL record and return a clean chunk, or null if invalid */
export function validateChunk(
  raw: unknown,
  maxChars: number
): { chunk: TranscriptChunk; warnings: string[] } | null {
  if (!raw || typeof raw !== 'object') return null;

  const r = raw as Record<string, unknown>;
  const warnings: string[] = [];

  // Required fields
  if (typeof r.id !== 'string' || !r.id) return null;
  if (typeof r.text !== 'string' || !r.text.trim()) return null;
  if (typeof r.doc_id !== 'string' || !r.doc_id) return null;
  if (typeof r.speaker !== 'string') return null;
  if (typeof r.ts_start !== 'number') return null;
  if (typeof r.ts_end !== 'number') return null;

  let text = normalizeText(r.text as string);

  // Enforce max chars by truncating (with warning)
  if (text.length > maxChars) {
    warnings.push(`Chunk ${r.id}: truncated from ${text.length} to ${maxChars} chars`);
    text = text.slice(0, maxChars);
  }

  return {
    chunk: {
      id: r.id as string,
      text,
      doc_id: r.doc_id as string,
      ts_start: r.ts_start as number,
      ts_end: r.ts_end as number,
      speaker: r.speaker as string,
    },
    warnings,
  };
}

/** Convert a validated chunk to metadata (aligned with embedding index) */
export function chunkToMetadata(chunk: TranscriptChunk): ChunkMetadata {
  return {
    id: chunk.id,
    doc_id: chunk.doc_id,
    ts_start: chunk.ts_start,
    ts_end: chunk.ts_end,
    speaker: chunk.speaker,
    text: chunk.text,
    charCount: chunk.text.length,
  };
}
