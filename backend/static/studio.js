'use strict';
const $ = (id) => document.getElementById(id);
const form = $('form'), input = $('image'), generate = $('generate'), status = $('status');
let originalUrl, resultUrl, active, generation = 0;
const styleMeta = {};

function clearResult() {
  if (resultUrl) URL.revokeObjectURL(resultUrl);
  resultUrl = undefined;
  $('result').hidden = true; $('result').removeAttribute('src'); $('result-empty').hidden = false;
  $('download').hidden = true; $('download').removeAttribute('href');
  $('metadata').textContent = 'Processing statistics appear here.';
}

function updateRangeOutputs() {
  $('colors-value').value = $('colors').value;
  $('intensity-value').value = `${Math.round(Number($('intensity').value) * 100)}%`;
}

function applyStyleDefaults(styleId) {
  const meta = styleMeta[styleId];
  if (!meta) return;
  $('style-help').textContent = meta.description || 'No description available.';
  const defaults = meta.defaults || {};
  if (typeof defaults.colors === 'number') $('colors').value = defaults.colors;
  if (typeof defaults.intensity === 'number') $('intensity').value = defaults.intensity;
  if (defaults.quality) $('quality').value = defaults.quality;
  const useColors = meta.controls?.colors !== false;
  $('colors-group').hidden = !useColors;
  $('colors').disabled = !useColors;
  const useQuality = meta.controls?.quality !== false;
  $('quality-group').hidden = !useQuality;
  $('quality').disabled = !useQuality;
  updateRangeOutputs();
}

input.addEventListener('change', () => {
  generation++; active?.abort(); generate.disabled = false; clearResult();
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  originalUrl = undefined; $('original').hidden = true; $('original').removeAttribute('src'); $('original-empty').hidden = false;
  const file = input.files[0];
  if (!file) { status.textContent = 'Select an image to begin.'; return; }
  if (file.size > 8 * 1024 * 1024) { input.value = ''; status.textContent = 'Choose an image smaller than 8 MB.'; return; }
  originalUrl = URL.createObjectURL(file); $('original').src = originalUrl; $('original').hidden = false; $('original-empty').hidden = true;
  status.textContent = 'Ready to generate.';
});

$('colors').addEventListener('input', updateRangeOutputs);
$('intensity').addEventListener('input', updateRangeOutputs);
$('style').addEventListener('change', () => applyStyleDefaults($('style').value));

form.addEventListener('submit', async (event) => {
  event.preventDefault(); if (!input.files[0] || generate.disabled) return;
  const id = ++generation; active = new AbortController(); const controller = active;
  const timer = setTimeout(() => controller.abort(), 60000);
  clearResult(); generate.disabled = true; status.textContent = 'Processing image…';
  const data = new FormData(form); const format = data.get('output_format');
  try {
    const response = await fetch('/api/v1/process', {method:'POST', body:data, signal:controller.signal});
    if (!response.ok) { const error = await response.json().catch(() => ({})); throw new Error(error.error || `Request failed (${response.status})`); }
    const blob = await response.blob(); if (id !== generation) return;
    if (!blob.type.startsWith('image/')) throw new Error('Unexpected server response.');
    resultUrl = URL.createObjectURL(blob); $('result').src = resultUrl; $('result').hidden = false; $('result-empty').hidden = true;
    $('download').href = resultUrl; $('download').download = `toonvision.${format === 'jpeg' ? 'jpg' : format}`; $('download').hidden = false;
    const engine = response.headers.get('X-Engine') || 'classical';
    const quality = response.headers.get('X-Quality') || $('quality').value;
    $('metadata').textContent = `${response.headers.get('X-Image-Width')} × ${response.headers.get('X-Image-Height')} px · ${response.headers.get('X-Processing-Ms')} ms server processing · ${format.toUpperCase()} · ${engine}${response.headers.get('X-Inference-Side') ? ' (512 px inference)' : ''}${quality === 'fixed' ? ' · fixed model resolution' : ` · ${quality}`}`;
    status.textContent = 'Image generated successfully.';
  } catch (error) {
    if (id === generation) status.textContent = error.name === 'AbortError' ? 'Request timed out or was cancelled.' : error.message;
  } finally {
    clearTimeout(timer); if (id === generation) { generate.disabled = false; active = undefined; }
  }
});
window.addEventListener('pagehide', () => { active?.abort(); if (originalUrl) URL.revokeObjectURL(originalUrl); if (resultUrl) URL.revokeObjectURL(resultUrl); });

fetch('/api/v1/capabilities').then(response => {
  if (!response.ok) throw new Error('Capabilities unavailable');
  return response.json();
}).then(({max_output_side}) => {
  const select = $('max_side');
  for (const option of [...select.options]) if (Number(option.value) > max_output_side) option.remove();
  if (max_output_side >= 2048 && ![...select.options].some(option => option.value === '2048')) select.add(new Option('2048 px', '2048'));
  if (!select.options.length) select.add(new Option(`${max_output_side} px`, String(max_output_side)));
  if (!select.value) select.selectedIndex = select.options.length - 1;
}).catch(() => {});

fetch('/api/v1/styles').then(r => { if (!r.ok) throw new Error(); return r.json(); }).then(({styles}) => {
  const select = $('style');
  select.innerHTML = '';
  for (const style of styles) {
    styleMeta[style.id] = style;
    select.add(new Option(style.label, style.id));
  }
  if (styleMeta.anime) $('model-status').textContent = `${styleMeta.anime.label} ready (CPU, 512 px inference).`;
  else $('model-status').textContent = 'Classical styles available. Neural model is not enabled or ready.';
  applyStyleDefaults(select.value || 'cartoon');
}).catch(() => {
  $('model-status').textContent = 'Neural model status unavailable.';
  applyStyleDefaults($('style').value);
});

updateRangeOutputs();
