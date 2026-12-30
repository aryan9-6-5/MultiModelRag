import { pickEngine } from './engines.js';
import { tokenize } from './search.js';

const $ = (id) => document.getElementById(id);
const say = (text) => { $('status').textContent = text; };
const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const engine = await pickEngine(say);
if (engine.samples) {
  await engine.loadSample();
  $('samples').hidden = false;
}
if (engine.uploads) {
  $('add').hidden = false;
  $('privacy').textContent = engine.private
    ? 'The file is read inside your browser and never uploaded. If an AI answer is available, only your question and the matching text are sent for it.'
    : 'The file is stored on the computer running this server.';
}

/** Page text is untrusted: it only ever becomes text nodes. */
function highlighted(text, words) {
  return text.split(/([a-z0-9]+)/i).map((part) => (words.has(part.toLowerCase()) ? make('mark', {}, part) : part));
}

/** Up to 320 characters around the first match. */
function excerpt(text, words) {
  const clean = text.replace(/\s+/g, ' ').trim();
  const at = Math.max(0, clean.toLowerCase().split(/([a-z0-9]+)/).reduce((s, p) => (s.hit ? s : words.has(p) ? { ...s, hit: true } : { at: s.at + p.length }), { at: 0 }).at - 60);
  const from = clean.length <= 320 || at >= clean.length - 60 ? 0 : at;
  return (from ? '… ' : '') + clean.slice(from, from + 320) + (clean.length > from + 320 ? ' …' : '');
}

function show(question, { results, answer }) {
  const unanswered = /^the document does not say\b/i.test((answer ?? '').trim()) && !/\[E\d/.test(answer);
  const words = new Set(tokenize(question));
  $('answer').replaceChildren(...(answer ?? '').split(/(\[E\d+(?:,\s*E\d+)*\])/).flatMap((part) => {
    if (!/^\[E\d/.test(part)) return [part];
    return part.match(/\d+/g).map(Number).filter((n) => n >= 1 && n <= results.length)
      .map((n) => make('a', { href: `#e${n}`, ariaLabel: `Evidence ${n}` }, String(n)));
  }));
  $('found').textContent = results.length ? (unanswered ? 'The closest parts, in case they help' : 'Found here') : 'Nothing matches that question';
  $('results').replaceChildren(...results.map((r, i) => make('li', { id: `e${i + 1}` },
    make('p', { className: 'where' }, `${i + 1}. ${r.image ? 'Picture' : 'Text'}${r.page ? ` on page ${r.page}` : ''}, ${r.source}`),
    r.image
      ? make('img', { src: r.image, loading: 'lazy', alt: r.text ? `Picture containing the text: ${excerpt(r.text, words)}` : 'Picture from the document' })
      : make('blockquote', {}, ...highlighted(excerpt(r.text ?? '', words), words)),
  )));
  $('output').hidden = false;
}

let busy = false;
async function work(task) {
  if (busy) return;
  busy = true;
  document.querySelectorAll('button, input').forEach((e) => { e.disabled = true; });
  try {
    await task();
  } catch (error) {
    say(error.message);
  } finally {
    busy = false;
    document.querySelectorAll('button, input').forEach((e) => { e.disabled = false; });
  }
}

const ask = (question) => work(async () => {
  $('output').hidden = true;
  say('Looking');
  const reply = await engine.answer(question);
  say('');
  show(question, reply);
});

$('form').addEventListener('submit', (e) => { e.preventDefault(); ask($('question').value.trim()); });
$('samples').addEventListener('click', (e) => {
  if (!e.target.dataset.q) return;
  $('question').value = e.target.dataset.q;
  ask(e.target.dataset.q);
});
$('file').addEventListener('change', () => {
  const [file] = $('file').files;
  if (file) work(async () => {
    say(`Reading ${file.name}`);
    await engine.add(file);
    say(`${file.name} is ready. Ask it something.`);
    $('question').value = '';
    $('samples').hidden = true;
    $('output').hidden = true;
    scrollTo({ top: 0, behavior: 'smooth' });
  }).then(() => { $('file').value = ''; $('question').focus({ preventScroll: true }); });
});
