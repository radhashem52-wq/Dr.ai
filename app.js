const MODEL_URL = 'model/model.json';
const LABELS = {0:'وضعیت خوب',1:'وضعیت متوسط',2:'وضعیت بد'};
let modelData = null;
const form = document.getElementById('prediction-form');
const fieldsRoot = document.getElementById('fields');
const statusEl = document.getElementById('model-status');
const submitBtn = document.getElementById('submit-btn');

function makeField(spec, index) {
  const wrap = document.createElement('div');
  wrap.className = 'field';
  const id = `field-${index}`;
  const label = document.createElement('label');
  label.htmlFor = id;
  label.textContent = spec.label;
  let input;
  if (spec.type === 'number') {
    input = document.createElement('input');
    input.type = 'number';
    input.min = spec.min ?? 0;
    input.max = spec.max ?? 100;
    input.step = spec.step ?? 1;
    input.value = String(spec.default ?? (spec.min ?? 0));
  } else {
    input = document.createElement('select');
    for (const opt of spec.options) {
      const option = document.createElement('option');
      option.value = opt.value;
      option.textContent = opt.label;
      input.appendChild(option);
    }
  }
  input.id = id;
  input.name = spec.key;
  input.required = true;
  wrap.append(label, input);
  fieldsRoot.appendChild(wrap);
}

function dense(input, layer) {
  const out = new Array(layer.bias.length).fill(0);
  for (let j = 0; j < out.length; j++) {
    let sum = layer.bias[j];
    for (let i = 0; i < input.length; i++) sum += input[i] * layer.weights[i][j];
    out[j] = sum;
  }
  return out;
}
function relu(values) { return values.map(v => Math.max(0, v)); }
function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - max));
  const sum = exps.reduce((a,b) => a+b, 0);
  return exps.map(v => v / sum);
}
function predict(values) {
  const a = relu(dense(values, modelData.dense1));
  const b = relu(dense(a, modelData.dense2));
  return softmax(dense(b, modelData.dense3));
}
function renderProbabilities(probs) {
  const root = document.getElementById('probabilities');
  root.replaceChildren();
  probs.forEach((p, i) => {
    const row = document.createElement('div');
    row.className = 'prob-row';
    const name = document.createElement('strong');
    name.textContent = LABELS[i] || `کلاس ${i}`;
    const track = document.createElement('div');
    track.className = 'track';
    const fill = document.createElement('div');
    fill.className = 'fill';
    fill.style.width = `${(p * 100).toFixed(2)}%`;
    track.appendChild(fill);
    const pct = document.createElement('span');
    pct.className = 'percent';
    pct.textContent = `${(p * 100).toFixed(1)}٪`;
    row.append(name, track, pct);
    root.appendChild(row);
  });
}

async function init() {
  const [fieldsRes, modelRes] = await Promise.all([
    fetch('model/fields.json'), fetch(MODEL_URL)
  ]);
  if (!fieldsRes.ok || !modelRes.ok) throw new Error('فایل‌های مدل پیدا نشدند.');
  const specs = await fieldsRes.json();
  modelData = await modelRes.json();
  specs.forEach(makeField);
  statusEl.textContent = `مدل آماده · دقت آزمون داخلی ${(modelData.metadata.test_accuracy * 100).toFixed(1)}٪`;
}
form.addEventListener('submit', event => {
  event.preventDefault();
  if (!modelData) return;
  const values = modelData.metadata.input_features.map(key => {
    const el = form.elements.namedItem(key);
    return Number(el.value);
  });
  if (values.some(v => !Number.isFinite(v))) return;
  const childCount = Number(form.elements.namedItem('6. child').value);
  const probs = predict(values);
  const warning = document.getElementById('input-warning');
  if (warning) warning.hidden = childCount <= 3;
  const best = probs.indexOf(Math.max(...probs));
  document.getElementById('class-name').textContent = LABELS[best] || `کلاس ${best}`;
  document.getElementById('class-number').textContent = best;
  renderProbabilities(probs);
  document.getElementById('result').hidden = false;
  document.getElementById('result').scrollIntoView({behavior:'smooth', block:'start'});
});
init().catch(err => {
  statusEl.textContent = 'خطا در بارگذاری مدل';
  submitBtn.disabled = true;
  console.error(err);
});
