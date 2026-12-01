/* DeepMood Studio — zero-build, dependency-free browser client. */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const presetNames = {amber:'Warm amber', bloom:'Soft bloom', mist:'Quiet mist', twilight:'After hours', film:'Sunday film', wild:'Golden wild'};
  let contentFile = null;
  let referenceFile = null;
  let selectedPreset = 'amber';
  let contentPreviewURL = null;
  let referencePreviewURL = null;
  let toastTimeout = null;

  const showToast = (message, error = false) => {
    const el = $('toast');
    el.textContent = message;
    el.classList.toggle('is-error', error);
    el.classList.add('is-visible');
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => el.classList.remove('is-visible'), 4600);
  };

  function validFile(file) {
    if (!file) return false;
    if (!['image/png','image/jpeg','image/webp'].includes(file.type)) {
      showToast('Please choose a JPG, PNG or WebP photograph.', true);
      return false;
    }
    if (file.size > 15 * 1024 * 1024) {
      showToast('This photo is over 15 MB. Please choose a smaller one.', true);
      return false;
    }
    return true;
  }

  function previewFile(type, file) {
    if (!validFile(file)) return;
    const isContent = type === 'content';
    if (isContent) {
      contentFile = file;
      if (contentPreviewURL) URL.revokeObjectURL(contentPreviewURL);
      contentPreviewURL = URL.createObjectURL(file);
      $('content-preview').src = contentPreviewURL;
      $('content-preview').hidden = false;
      $('content-empty').hidden = true;
      $('content-replace').hidden = false;
      $('content-drop').classList.add('has-photo');
      showToast('Original photograph added. Choose your inspiration next.');
    } else {
      referenceFile = file;
      if (referencePreviewURL) URL.revokeObjectURL(referencePreviewURL);
      referencePreviewURL = URL.createObjectURL(file);
      $('reference-preview').src = referencePreviewURL;
      $('reference-preview').hidden = false;
      $('reference-empty').hidden = true;
      $('reference-replace').hidden = false;
      $('reference-tag').textContent = 'Your custom reference';
      document.querySelectorAll('[data-preset]').forEach(button => {
        button.classList.remove('selected');
        button.setAttribute('aria-pressed', 'false');
      });
      showToast('Custom inspiration added. Your image is ready to transform.');
    }
  }

  function setPreset(preset) {
    if (!presetNames[preset]) return;
    selectedPreset = preset;
    referenceFile = null;
    $('reference-input').value = '';
    if (referencePreviewURL) URL.revokeObjectURL(referencePreviewURL);
    referencePreviewURL = null;
    $('reference-preview').src = `/assets/images/${preset}.jpg`;
    $('reference-preview').hidden = false;
    $('reference-empty').hidden = true;
    $('reference-replace').hidden = false;
    $('reference-drop').classList.add('has-photo');
    $('reference-tag').textContent = `Selected: ${presetNames[preset]}`;
    document.querySelectorAll('[data-preset]').forEach(button => {
      const selected = button.dataset.preset === preset;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    });
    showToast(`${presetNames[preset]} selected. Ready when you are.`);
  }

  function wireDrop(type) {
    const input = $(`${type}-input`), drop = $(`${type}-drop`);
    drop.addEventListener('click', () => input.click());
    drop.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault(); input.click();
      }
    });
    input.addEventListener('change', () => previewFile(type, input.files?.[0]));
    for (const eventName of ['dragenter','dragover']) {
      drop.addEventListener(eventName, event => { event.preventDefault(); drop.classList.add('is-over'); });
    }
    for (const eventName of ['dragleave','drop']) {
      drop.addEventListener(eventName, event => { event.preventDefault(); drop.classList.remove('is-over'); });
    }
    drop.addEventListener('drop', event => {
      const file = event.dataTransfer?.files?.[0];
      if (file) previewFile(type, file);
    });
  }

  async function tryExample() {
    try {
      const response = await fetch('/assets/images/example_photo.jpg');
      if (!response.ok) throw new Error('Could not load the example photo.');
      const blob = await response.blob();
      previewFile('content', new File([blob], 'deepmood-example.jpg', {type:'image/jpeg'}));
      $('content-drop').scrollIntoView({behavior:'smooth', block:'center'});
    } catch (err) { showToast(err.message, true); }
  }

  function updateIntensity() {
    const value = Number($('intensity').value);
    $('intensity-output').textContent = `${value}%`;
    $('intensity').style.background = `linear-gradient(90deg,#648d76 ${value}%,#e1e8de ${value}%)`;
  }

  function setCompare(value) {
    const percent = Math.max(0, Math.min(100, Number(value)));
    $('compare-stage').style.setProperty('--pos', `${percent}%`);
  }

  function describeError(result, fallback) {
    const detail = result?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return 'Please check the selected photos and settings.';
    return fallback;
  }

  async function generate(event) {
    event.preventDefault();
    if (!contentFile) {
      showToast('Add your original photograph first, or click “Try an example”.', true);
      $('content-drop').focus();
      return;
    }
    const button = $('generate-button');
    button.disabled = true;
    $('generate-label').textContent = 'Creating your mood...';
    $('loading-overlay').hidden = false;
    try {
      const data = new FormData();
      data.append('content', contentFile, contentFile.name);
      if (referenceFile) data.append('reference', referenceFile, referenceFile.name);
      data.append('preset', selectedPreset);
      data.append('intensity', String(Number($('intensity').value) / 100));
      data.append('size', $('size').value);
      const response = await fetch('/api/transfer', {method:'POST', body:data});
      let body = {};
      try { body = await response.json(); } catch (_) { /* use generic message below */ }
      if (!response.ok) throw new Error(describeError(body, `Could not process this image (HTTP ${response.status}).`));
      $('before-image').src = body.original;
      $('after-image').src = body.result;
      $('output-size').textContent = `${body.width} × ${body.height} px`;
      $('download-button').href = body.result;
      $('download-button').download = `deepmood-${Date.now()}.png`;
      $('result-model').textContent = body.checkpoint === 'deepmood_color_500.pt' ? '500-photo trained CNN' : 'From-scratch demo CNN';
      $('result-device').textContent = String(body.device).toUpperCase();
      const m = body.metrics || {};
      $('metric-before-after').textContent = `${Number(m.palette_distance_before).toFixed(4)}  →  ${Number(m.palette_distance_after).toFixed(4)}`;
      const improvement = m.palette_distance_reduction_percent;
      $('metric-description').textContent = improvement === null || improvement === undefined
        ? 'Lower means closer color statistics.'
        : improvement > 0 ? `${improvement}% closer to the reference palette (RGB proxy).` : improvement < 0 ? `${Math.abs(improvement).toFixed(1)}% farther from the reference palette (RGB proxy).` : 'No change in palette distance.';
      $('compare-range').value = '50';
      setCompare(50);
      $('result-section').hidden = false;
      window.setTimeout(() => $('result-section').scrollIntoView({behavior:'smooth', block:'start'}), 100);
      showToast('Your new atmosphere is ready. Drag to compare, then download it.');
    } catch (err) {
      showToast(err.message || 'Something went wrong. Please try again.', true);
    } finally {
      $('loading-overlay').hidden = true;
      button.disabled = false;
      $('generate-label').textContent = 'Create my mood';
    }
  }

  async function fetchStatus() {
    try {
      const response = await fetch('/api/status');
      if (!response.ok) throw new Error('Model unavailable');
      const info = await response.json();
      const status = $('sidebar-model-status');
      const strong = status.querySelector('strong'), small = status.querySelector('small');
      strong.textContent = info.ready ? 'Model ready' : 'Model not found';
      small.textContent = info.label;
      status.querySelector('.status-dot').style.backgroundColor = info.ready ? '#78a88b' : '#c18c79';
      $('about-dataset-count').textContent = info.dataset_count || '—';
      $('model-description').textContent = info.is_full
        ? `${info.training_images} training photos · model automatically loaded from your checkpoint.`
        : (info.ready ? 'Sample-trained model loaded. Your 500-photo checkpoint will be used when copied to checkpoints/.' : 'Place your .pt model in the checkpoints/ folder.');
      if (!info.ready) showToast('Your trained model is missing. Check your checkpoints folder.', true);
    } catch (err) {
      $('sidebar-model-status').querySelector('strong').textContent = 'Status unavailable';
    }
  }

  function start() {
    wireDrop('content'); wireDrop('reference');
    $('example-button').addEventListener('click', tryExample);
    // Native anchor navigation reveals all six choices; keep custom references until a preset is chosen.
    $('browse-moods').addEventListener('click', () => $('moods').focus({preventScroll:true}));
    document.querySelectorAll('[data-preset]').forEach(button => button.addEventListener('click', () => setPreset(button.dataset.preset)));
    $('intensity').addEventListener('input', updateIntensity);
    updateIntensity();
    $('compare-range').addEventListener('input', ev => setCompare(ev.target.value));
    $('transfer-form').addEventListener('submit', generate);
    $('create-again').addEventListener('click', () => $('create-workspace').scrollIntoView({behavior:'smooth'}));
    $('mobile-menu').addEventListener('click', () => $('sidebar').classList.toggle('is-open'));
    document.querySelectorAll('[data-nav]').forEach(link => link.addEventListener('click', () => {
      document.querySelectorAll('[data-nav]').forEach(other => other.classList.remove('is-active'));
      link.classList.add('is-active');
      $('sidebar').classList.remove('is-open');
    }));
    fetchStatus();
  }
  document.addEventListener('DOMContentLoaded', start);
})();
