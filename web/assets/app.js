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
  let downloadObjectURL = null;
  let downloadFilename = 'deepmood-creation.png';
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

  // Uploaded references remain available when switching between a preset and Custom.
  let customReferenceFile = null;

  function updateCustomSelection(active) {
    const card = $('custom-preset');
    card.classList.toggle('selected', active);
    card.setAttribute('aria-pressed', String(active));
  }

  function previewFile(type, file) {
    if (!validFile(file)) return;
    if (type === 'content') {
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
      customReferenceFile = file;
      referenceFile = file;
      if (referencePreviewURL) URL.revokeObjectURL(referencePreviewURL);
      referencePreviewURL = URL.createObjectURL(file);
      $('reference-preview').src = referencePreviewURL;
      $('custom-preset').hidden = false;
      document.querySelectorAll('[data-preset]').forEach(button => {
        button.classList.remove('selected');
        button.setAttribute('aria-pressed', 'false');
      });
      updateCustomSelection(true);
      showToast('Custom reference selected. Your photo is ready to transform.');
    }
  }

  function setPreset(preset) {
    if (!presetNames[preset]) return;
    selectedPreset = preset;
    referenceFile = null;
    updateCustomSelection(false);
    document.querySelectorAll('[data-preset]').forEach(button => {
      const selected = button.dataset.preset === preset;
      button.classList.toggle('selected', selected);
      button.setAttribute('aria-pressed', String(selected));
    });
    showToast(`${presetNames[preset]} selected. Ready when you are.`);
  }

  function selectCustomReference() {
    if (!customReferenceFile) return;
    referenceFile = customReferenceFile;
    document.querySelectorAll('[data-preset]').forEach(button => {
      button.classList.remove('selected');
      button.setAttribute('aria-pressed', 'false');
    });
    updateCustomSelection(true);
    showToast('Your custom reference is selected.');
  }

  function wireDrop(type) {
    const input = $(`${type}-input`), drop = $(`${type}-drop`);
    drop.addEventListener('click', () => {
      if (type === 'reference') input.value = ''; // Allow choosing the same file again.
      input.click();
    });
    if (drop.tagName !== 'BUTTON') {
      drop.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault(); input.click();
        }
      });
    }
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
      scrollToSection($('content-drop'));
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

  function downloadResult() {
    if (!downloadObjectURL) {
      showToast('Generate an image before downloading.', true);
      return;
    }
    // A temporary anchor starts the download, but the visible button has no
    // URL attached, so browser status bars show nothing on hover.
    const link = document.createElement('a');
    link.href = downloadObjectURL;
    link.download = downloadFilename;
    link.hidden = true;
    document.body.appendChild(link);
    link.click();
    link.remove();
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
      // Prepare a reusable PNG object URL; the Download button has no href.
      // Keep the current object URL alive until the next successful generation.
      const pngResponse = await fetch(body.result);
      if (!pngResponse.ok) throw new Error('Could not prepare the PNG download.');
      const pngBlob = await pngResponse.blob();
      const nextDownloadURL = URL.createObjectURL(pngBlob);
      const previousDownloadURL = downloadObjectURL;
      downloadObjectURL = nextDownloadURL;
      downloadFilename = `deepmood-${Date.now()}.png`;
      $('download-button').disabled = false;
      if (previousDownloadURL) URL.revokeObjectURL(previousDownloadURL);
      $('result-model').textContent = body.training_images == null
        ? 'From-scratch CNN' : `CNN trained on ${body.training_images} photos`;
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
      window.setTimeout(() => scrollToSection($('result-section')), 100);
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
      const response = await fetch('/api/status', {cache:'no-store'});
      if (!response.ok) throw new Error('Model unavailable');
      const info = await response.json();
      const status = $('sidebar-model-status');
      const strong = status.querySelector('strong'), small = status.querySelector('small');
      strong.textContent = info.ready ? 'Model ready' : 'Model unavailable';
      small.textContent = info.label;
      status.querySelector('.status-dot').style.backgroundColor = info.ready ? '#78a88b' : '#c18c79';
      $('about-dataset-count').textContent = info.ready ? (info.training_images ?? '—') : '—';
      $('model-description').textContent = info.ready
        ? 'From-scratch CNN for reference-guided color and light.'
        : 'Inference model is not available.';
      if (!info.ready) showToast('Mood transfer is unavailable while the inference model is offline.', true);
    } catch (err) {
      const status = $('sidebar-model-status');
      status.querySelector('strong').textContent = 'Status unavailable';
      status.querySelector('small').textContent = 'Cannot reach the model service.';
      status.querySelector('.status-dot').style.backgroundColor = '#c18c79';
      $('model-description').textContent = 'Model status unavailable. Refresh to retry.';
      $('about-dataset-count').textContent = '—';
    }
  }

  function scrollToSection(section) {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    section.scrollIntoView({behavior: reducedMotion ? 'auto' : 'smooth', block:'start'});
  }

  // Map visible content sections to their matching sidebar navigation links.
  function setActiveNavigation(hash) {
    document.querySelectorAll('[data-nav]').forEach(link => {
      const active = link.getAttribute('href') === hash;
      link.classList.toggle('is-active', active);
      if (active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }

  function initScrollSpy() {
    const targets = [
      {element: document.querySelector('.hero'), hash:'#studio'},
      {element: $('create-workspace'), hash:'#studio'},
      {element: $('moods'), hash:'#moods'},
      {element: $('how-it-works'), hash:'#how-it-works'},
      {element: $('model-info'), hash:'#model-info'}
    ].filter(item => item.element);

    function updateActiveSection() {
      const triggerY = window.innerHeight * 0.28;
      let current = '#studio';
      for (const item of targets) {
        if (item.element.getBoundingClientRect().top <= triggerY) current = item.hash;
      }
      const bottomReached = window.scrollY + window.innerHeight >=
        document.documentElement.scrollHeight - 4;
      if (bottomReached && $('model-info').getBoundingClientRect().top < window.innerHeight) {
        current = '#model-info';
      }
      setActiveNavigation(current);
    }

    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(updateActiveSection, {
        rootMargin: '-18% 0px -58% 0px',
        threshold: 0
      });
      targets.forEach(item => observer.observe(item.element));
    }
    // Keep the highlight precise during long sections and smooth anchor scrolling.
    let queued = false;
    window.addEventListener('scroll', () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        updateActiveSection();
      });
    }, {passive:true});
    window.addEventListener('resize', updateActiveSection);
    updateActiveSection();
  }

  function start() {
    wireDrop('content'); wireDrop('reference');
    $('example-button').addEventListener('click', tryExample);
    $('custom-preset').addEventListener('click', selectCustomReference);
    document.querySelectorAll('[data-preset]').forEach(button => button.addEventListener('click', () => setPreset(button.dataset.preset)));
    $('intensity').addEventListener('input', updateIntensity);
    updateIntensity();
    $('compare-range').addEventListener('input', ev => setCompare(ev.target.value));
    $('transfer-form').addEventListener('submit', generate);
    $('download-button').addEventListener('click', downloadResult);
    $('create-again').addEventListener('click', () => scrollToSection($('create-workspace')));
    const sidebar = $('sidebar');
    const menuButton = $('mobile-menu');
    const mobileQuery = window.matchMedia('(max-width: 900px)');
    function syncNavigation() {
      const mobile = mobileQuery.matches;
      const isOpen = mobile && sidebar.classList.contains('is-open');
      sidebar.inert = mobile && !isOpen;
      menuButton.setAttribute('aria-expanded', String(isOpen));
      menuButton.setAttribute('aria-label', isOpen ? 'Close navigation' : 'Open navigation');
    }
    function closeNavigation(restoreFocus = false) {
      sidebar.classList.remove('is-open');
      syncNavigation();
      if (restoreFocus && mobileQuery.matches) menuButton.focus();
    }
    menuButton.addEventListener('click', () => {
      const opening = !sidebar.classList.contains('is-open');
      sidebar.classList.toggle('is-open', opening);
      syncNavigation();
      if (opening) sidebar.querySelector('.nav-link')?.focus();
      else menuButton.focus();
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && sidebar.classList.contains('is-open')) closeNavigation(true);
    });
    document.addEventListener('pointerdown', event => {
      if (mobileQuery.matches && sidebar.classList.contains('is-open') && !sidebar.contains(event.target) && !menuButton.contains(event.target)) closeNavigation();
    });
    window.addEventListener('resize', () => {
      if (!mobileQuery.matches) sidebar.classList.remove('is-open');
      syncNavigation();
    });
    document.querySelectorAll('[data-nav]').forEach(link => link.addEventListener('click', () => {
      setActiveNavigation(link.getAttribute('href'));
      closeNavigation();
    }));
    syncNavigation();
    initScrollSpy();
  }
  document.addEventListener('DOMContentLoaded', () => {
    // Model availability should update even if unrelated editor controls fail.
    fetchStatus();
    start();
  });
})();
