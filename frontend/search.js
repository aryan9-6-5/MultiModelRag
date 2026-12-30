// The same keyword search and rank fusion as app/retrieval/keyword.py and app/ranking/reranker.py,
// for when the page runs without a server. tests/test_web_search.py checks that both give the same order.
const STOP = new Set('a an and are as at be by did do does for from how in is it of on or that the this to was were what when where which who why with'.split(' '));
const K1 = 1.5, B = 0.75, RRF_K = 60;

export const tokenize = (text) => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter((w) => !STOP.has(w));

export function keywordSearch(chunks, query, topK) {
  const docs = chunks.filter((c) => c.text).map((chunk) => {
    const counts = new Map();
    const words = tokenize(chunk.text);
    for (const w of words) counts.set(w, (counts.get(w) ?? 0) + 1);
    return { chunk, counts, length: words.length };
  });
  const average = docs.reduce((n, d) => n + d.length, 0) / (docs.length || 1);
  const words = [...new Set(tokenize(query))];
  const df = new Map(words.map((w) => [w, docs.filter((d) => d.counts.has(w)).length]));
  return docs
    .map(({ chunk, counts, length }) => ({
      chunk,
      score: words.reduce((sum, w) => {
        const tf = counts.get(w);
        if (!tf) return sum;
        const idf = Math.log(1 + (docs.length - df.get(w) + 0.5) / (df.get(w) + 0.5));
        return sum + (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * length) / average));
      }, 0),
    }))
    .filter((d) => d.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map((d) => d.chunk);
}

export function vectorSearch(chunks, vector, topK) {
  const dot = (a) => a.reduce((n, x, i) => n + x * vector[i], 0);
  return chunks
    .filter((c) => c.vector)
    .map((chunk) => ({ chunk, score: dot(chunk.vector) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .map((d) => d.chunk);
}

/** Ranks are comparable between lists; raw scores are not. */
export function fuse(rankings, topK) {
  const scores = new Map();
  for (const ranking of rankings) {
    ranking.forEach((chunk, i) => scores.set(chunk, (scores.get(chunk) ?? 0) + 1 / (RRF_K + i + 1)));
  }
  const seen = new Set();
  return [...scores.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([chunk]) => chunk)
    .filter((c) => {
      const words = [...new Set(c.text?.toLowerCase().match(/[a-z0-9]+/g) ?? [])].sort().join(' ');
      if (!words) return true;
      const key = `${c.modality}|${words}`;
      return !seen.has(key) && seen.add(key);
    })
    .slice(0, topK);
}
