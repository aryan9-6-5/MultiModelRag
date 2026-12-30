import { fuse, keywordSearch, vectorSearch } from './search.js';

// Two ways to do the same job. With the Python server running, it does everything. Without it (the public page),
// the browser does: files never leave the device, and only the question and the matching text go out for an answer.

const post = async (url, options) => {
  const res = await fetch(url, { method: 'POST', ...options });
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new Error(body?.detail ?? body?.error ?? 'The server could not do that.');
  return body;
};
const json = (body) => ({ headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

export async function pickEngine(onProgress) {
  try {
    const res = await fetch('health');
    const health = await res.json();
    if (health.status === 'ok') return serverEngine(health);
  } catch {
    // no server behind this page
  }
  return browserEngine(onProgress);
}

function serverEngine(health) {
  const shape = (e) => ({ modality: e.modality, source: e.source, page: e.page_number, text: e.text_preview, image: e.image_url });
  return {
    private: false,
    uploads: health.uploads_enabled,
    samples: false,
    async add(file) {
      const form = new FormData();
      form.append('file', file);
      const added = await post('ingest', { body: form });
      return added.reduce((n, r) => n + r.n_chunks, 0);
    },
    async search(question) {
      return (await post('search', json({ query_text: question }))).results.map(shape);
    },
    async answer(question) {
      const r = await post('query', json({ query: question }));
      return { results: r.evidence.map(shape), answer: r.success ? r.answer : null };
    },
  };
}

const CDN = 'https://cdn.jsdelivr.net/npm/';
const MODEL = 'Xenova/clip-vit-base-patch32';
const MIN_SIDE = 100;

function browserEngine(onProgress) {
  const chunks = [];
  let clip = null; // a promise, once asked for
  let ocr = null;

  function loadClip() {
    clip ??= (async () => {
      const t = await import(`${CDN}@huggingface/transformers@3.8.1`);
      const sizes = {};
      const progress_callback = (p) => {
        if (p.status !== 'progress' || !p.total) return;
        sizes[p.file] = [p.loaded, p.total];
        const [done, all] = Object.values(sizes).reduce(([a, b], [x, y]) => [a + x, b + y], [0, 0]);
        onProgress(`Getting the picture model, ${Math.round(done / 1e6)} of ${Math.round(all / 1e6)} MB. Only the first time.`);
      };
      const options = { dtype: 'q8', progress_callback };
      const [tokenizer, textModel, processor, visionModel] = await Promise.all([
        t.AutoTokenizer.from_pretrained(MODEL, options), t.CLIPTextModelWithProjection.from_pretrained(MODEL, options),
        t.AutoProcessor.from_pretrained(MODEL, options), t.CLIPVisionModelWithProjection.from_pretrained(MODEL, options),
      ]);
      const unit = (v) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
      return {
        async text(value) {
          const { text_embeds } = await textModel(tokenizer([value], { padding: true, truncation: true }));
          return unit([...text_embeds.data]);
        },
        async image(url) {
          const { image_embeds } = await visionModel(await processor(await t.RawImage.read(url)));
          return unit([...image_embeds.data]);
        },
      };
    })().catch((error) => { clip = null; throw error; }); // allow another try after a dropped connection
    return clip;
  }

  async function readPicture(canvas) {
    onProgress('Reading the text inside the picture');
    ocr ??= import(`${CDN}tesseract.js@5.1.1/dist/tesseract.esm.min.js`).then((m) => (m.default ?? m).createWorker('eng'));
    const { data } = await (await ocr).recognize(canvas);
    return data.text.trim() || null;
  }

  async function addPicture(canvas, source, page, isScan) {
    const text = await readPicture(canvas);
    const blob = await new Promise((done) => canvas.toBlob(done, 'image/webp', 0.85));
    chunks.push({ modality: 'image', source, page, text, image: URL.createObjectURL(blob) });
    if (isScan && text) addText(text, source, page);
  }

  function addText(text, source, page) {
    const words = text.split(/\s+/).filter(Boolean);
    for (let i = 0; i < words.length; i += 180) {
      chunks.push({ modality: 'text', source, page, text: words.slice(i, i + 220).join(' ') });
      if (i + 220 >= words.length) break;
    }
  }

  async function addPdf(file) {
    const pdfjs = await import(`${CDN}pdfjs-dist@4.10.38/build/pdf.min.mjs`);
    // a worker must come from this site, so a small local file loads the real one
    pdfjs.GlobalWorkerOptions.workerPort ??= new Worker('pdf-worker.js', { type: 'module' });
    const doc = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
    const seen = new Set();
    for (let n = 1; n <= doc.numPages; n++) {
      onProgress(`Reading page ${n} of ${doc.numPages}`);
      const page = await doc.getPage(n);
      const text = (await page.getTextContent()).items.map((i) => i.str + (i.hasEOL ? '\n' : '')).join('').trim();
      const ops = await page.getOperatorList();
      const names = ops.argsArray.filter((_, i) => ops.fnArray[i] === pdfjs.OPS.paintImageXObject).map((a) => a[0]);
      if (text) addText(text, file.name, n);
      else if (ops.fnArray.length) await addPicture(await renderPage(page), file.name, n, true);
      if (!text) continue;
      for (const name of new Set(names)) {
        const canvas = toCanvas(await new Promise((done) => (name.startsWith('g_') ? page.commonObjs : page.objs).get(name, done)));
        if (!canvas || Math.min(canvas.width, canvas.height) < MIN_SIDE) continue;
        const print = canvas.toDataURL('image/webp', 0.1); // the same logo on every page counts once
        if (seen.has(print)) continue;
        seen.add(print);
        await addPicture(canvas, file.name, n, false);
      }
      page.cleanup();
    }
  }

  return {
    private: true,
    uploads: true,
    samples: true,
    async loadSample() {
      const sample = await (await fetch('sample/sample.json')).json();
      chunks.push(...sample.chunks.map((c) => ({ ...c, source: sample.name, isSample: true })));
    },
    async add(file) {
      const before = chunks.length;
      if (/\.pdf$/i.test(file.name)) await addPdf(file);
      else if (/\.(txt|md)$/i.test(file.name)) addText(await file.text(), file.name, null);
      else if (/\.(png|jpe?g|webp)$/i.test(file.name)) await addPicture(await fileToCanvas(file), file.name, null, false);
      else throw new Error('Use a PDF, an image, or a text file.');
      const added = chunks.length - before;
      if (!added) throw new Error('Nothing readable was found in that file.');
      const own = chunks.filter((c) => !c.isSample); // the invented report must not mix with real files
      chunks.splice(0, chunks.length, ...own);
      return added;
    },
    async search(question) {
      const lists = [keywordSearch(chunks, question, 10)];
      try {
        const model = await loadClip();
        for (const c of chunks) {
          if (c.vector) continue;
          onProgress(c.image ? 'Looking at the pictures' : 'Reading the text');
          c.vector = c.image ? await model.image(new URL(c.image, location.href).href) : await model.text(c.text);
        }
        const vector = await model.text(question);
        for (const kind of ['text', 'image']) lists.push(vectorSearch(chunks.filter((c) => c.modality === kind), vector, 10));
      } catch (error) {
        console.warn('Picture search is unavailable, using words only', error);
      }
      return fuse(lists, 4);
    },
    async answer(question) {
      const results = await this.search(question);
      const evidence = results.map((r) => ({ kind: r.modality, page: r.page, text: (r.text ?? '').slice(0, 1500) }));
      try {
        return { results, answer: (await post('api/answer', json({ question, evidence }))).answer };
      } catch {
        return { results, answer: null };
      }
    },
  };
}

async function renderPage(page) {
  const viewport = page.getViewport({ scale: Math.min(2.5, 1800 / page.getViewport({ scale: 1 }).height) });
  const canvas = blank(viewport.width, viewport.height);
  await page.render({ canvasContext: canvas.getContext('2d'), viewport }).promise;
  return canvas;
}

function blank(width, height) {
  return Object.assign(document.createElement('canvas'), { width: Math.round(width), height: Math.round(height) });
}

async function fileToCanvas(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 2000 / Math.max(bitmap.width, bitmap.height));
  const canvas = blank(bitmap.width * scale, bitmap.height * scale);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** pdf.js hands images over as a bitmap, or as raw grey, RGB or RGBA bytes. */
function toCanvas(img) {
  if (!img?.width) return null;
  const canvas = blank(img.width, img.height);
  const ctx = canvas.getContext('2d');
  if (img.bitmap) { ctx.drawImage(img.bitmap, 0, 0); return canvas; }
  const pixels = img.width * img.height, step = img.data?.length / pixels;
  if (step !== 3 && step !== 4) return null;
  const out = ctx.createImageData(img.width, img.height);
  for (let i = 0; i < pixels; i++) {
    for (let k = 0; k < 3; k++) out.data[i * 4 + k] = img.data[i * step + k];
    out.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return canvas;
}
