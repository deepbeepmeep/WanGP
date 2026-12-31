// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Both web apps mount the same routes directly below their own authenticated base.
(() => {
  const endpoint = new URL('.', document.currentScript.src).href.slice(0, -1);
  let panel, badge, owner, report, dismissed, timer, request = 0;
  const running = r => ['armed', 'running'].includes(r?.status);
  const pendingPlayback = r => r?.mode === 'next' && r.status === 'done' && r.owner === 'Soulmancer' && !r.sections['Browser playback (ms)'];
  const el = key => panel.querySelector('[data-part="' + key + '"]');

  function text(r) {
    const lines = ['WanGP · ' + r.owner + ' performance diagnostics · ' + r.mode + ' · ' + r.status];
    if (r.created) lines.push('Run ' + r.created + ' · report format ' + r.schema);
    const display = r.sections['Browser playback (ms)']?.['Input to display'];
    const picture = r.sections['First speaking picture (ms)']?.['Input to picture'];
    if (display != null) lines.push('Playback began after ' + (display / 1000).toFixed(2) + ' s');
    if (picture != null) lines.push('First speaking picture after ' + (picture / 1000).toFixed(2) + ' s');
    if (pendingPlayback(r)) lines.push('Browser measurements unavailable or playback still in progress.');
    if (r.elapsed_ms != null && !picture) lines.push((r.mode === 'next' ? 'Measured turn ' : 'Total test duration ') + (r.elapsed_ms / 1000).toFixed(2) + ' s');
    if (r.status !== 'done') lines.push(r.step);
    for (const f of r.findings) lines.push('', f.title, f.evidence, ...(f.action ? [f.action] : []));
    for (const [section, values] of Object.entries(r.sections)) {
      lines.push('', section);
      for (let [name, value] of Object.entries(values)) {
        if (Array.isArray(value)) value = value.join(', ');
        if (value && typeof value === 'object') value = Object.entries(value).map(([k, v]) => k + ' ' + v).join(', ');
        lines.push('  ' + name + '    ' + (value ?? '—'));
      }
    }
    return lines.join('\n');
  }

  function show(r) {
    const busy = running(r);
    for (const button of panel.querySelectorAll('[data-test]')) button.disabled = busy;
    el('stop').hidden = !busy;
    el('copy').disabled = el('export').disabled = el('json').disabled = !r?.id;
    el('progress').hidden = !busy;
    el('status').textContent = pendingPlayback(r) && Date.now() < waitUntil ? 'Waiting for browser playback' : r?.step || 'Ready';
    el('message').textContent = pendingPlayback(r)
      ? 'This report only has server timings so far. For stutters, let the first speaker finish and wait for Browser playback before downloading.'
      : '';
    if (r?.id && (r.revision !== report?.revision || r.id !== report?.id)) {
      el('report').textContent = text(r);
      if (r.id !== report?.id) el('report').scrollTop = 0;
    }
    badge.textContent = busy ? (r.status === 'armed' ? 'Measuring next reply' : 'Diagnostics running') : 'View diagnostics';
    badge.hidden = panel.open || !r?.id || r.id === dismissed;
    report = r;
  }

  async function refresh(mode = '') {
    clearTimeout(timer);
    const number = ++request;
    try {
      if (mode) for (const button of panel.querySelectorAll('[data-test]')) button.disabled = true;
      const response = await fetch(endpoint + (mode ? '/' + mode : ''), mode ? {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({id: report?.id})
      } : {cache: 'no-store'});
      const data = await response.json();
      if (number !== request) return;
      if (!response.ok) throw new Error(data.detail || 'Could not start diagnostics.');
      if (mode === 'cancel') return refresh();
      show(data);
      if (mode === 'next') panel.close();
      if (running(data)) timer = setTimeout(refresh, 900);
      else if (pendingPlayback(data) && (panel.open || data.id !== dismissed) && Date.now() < waitUntil) timer = setTimeout(refresh, 1500);
    } catch (error) {
      if (number !== request) return;
      show(report);
      el('message').textContent = error.message;
    }
  }
  let waitUntil = 0;

  function create() {
    const soulmancer = owner === 'Soulmancer';
    const style = document.createElement('style');
    style.textContent = `
      #performance-test { color-scheme:light dark; font:14px/1.45 system-ui,sans-serif; width:min(750px,94vw); max-width:94vw; padding:0;
        border:1px solid #8794ab66; border-radius:17px; box-shadow:0 18px 70px #0005; color:CanvasText; background:Canvas; margin:auto }
      #performance-test::backdrop { background:#09132477 }
      #performance-test[open] { display:flex; flex-direction:column; max-height:90dvh; overflow:auto }
      #performance-test [hidden],#performance-badge[hidden] {display:none!important}
      #performance-test header,#performance-test footer,#performance-test .test-line { display:flex; align-items:center; flex-wrap:wrap; gap:8px; padding:12px 18px; flex-shrink:0 }
      #performance-test header { font-size:17px; font-weight:650; border-bottom:1px solid #8794ab44 }
      #performance-test footer { border-top:1px solid #8794ab44 }
      #performance-test button,#performance-badge,[data-performance-diagnostics] { font:600 13px/1.25 system-ui,sans-serif; padding:9px 13px;
        border-radius:9px; border:1px solid #8794ab77; cursor:pointer; color:inherit; background:#8794ab12 }
      #performance-test button {width:auto}
      #performance-test button:enabled:hover,[data-performance-diagnostics]:hover {background:#8092df33}
      #performance-test button:disabled { opacity:.5; cursor:default }
      #performance-test [data-test=quick],#performance-badge { background:#294fb4; color:white }
      #performance-test [data-test=quick]:enabled:hover { background:#234194 }
      #performance-test p { margin:12px 18px 0; font-size:13px; color:inherit }
      #performance-test [data-part=message] {color:light-dark(#a03020,#ffa08c);font-weight:550; padding:0 18px}
      #performance-test pre { margin:8px 18px 14px; padding:12px; white-space:pre-wrap; overflow-wrap:anywhere; text-align:left;
        background:#8596b112; color:inherit; border-radius:9px; font:13px/1.55 ui-monospace,monospace; max-height:43dvh; min-height:110px; overflow:auto; user-select:text }
      #performance-test pre:empty {display:none}
      #performance-test [data-part=status] {flex:1; font-weight:600}
      #performance-test progress {height:6px; width:100%; accent-color:#457aec}
      #performance-badge { position:fixed; right:16px; top:10px; z-index:2147483645; box-shadow:0 2px 8px #0003 }
      @media (max-height:550px) { #performance-test pre { flex-shrink:0 } }
    `;
    document.head.append(style);
    panel = document.createElement('dialog');
    panel.id = 'performance-test';
    panel.setAttribute('aria-label', owner + ' Performance Diagnostics');
    panel.innerHTML = `
      <header>${owner} Performance Diagnostics<button type="button" style="margin-left:auto" data-part="close">Close</button></header>
      <p>Quick tests local Deepy prompt processing, decoding and GPU handoff${soulmancer ? ', then ZONOS, directions and video using a built-in character' : ''}. Full adds a longer context and a comparison with speculation off when available${soulmancer ? ', plus single reads, 15 seconds of speech and a portrait change' : ''}.</p>
      <p>Isolated tests require an idle session. They use saved settings, may load checkpoints and release tested models afterward. Diagnose Next Reply measures a live ${soulmancer ? 'first speaking line' : 'turn'} instead. Reports omit prompts, replies, files and media.</p>
      <div class="test-line"><button data-test="quick">Quick Diagnosis</button><button data-test="full">Full Diagnosis</button><button data-test="next">Diagnose Next Reply</button></div>
      <div class="test-line"><span data-part="status" role="status">Ready</span><button hidden data-part="stop">Cancel Test</button><progress hidden data-part="progress" aria-label="Running test"></progress></div>
      <div role="alert" data-part="message"></div>
      <pre tabindex="0" data-part="report"></pre>
      <footer><button disabled data-part="export" title="Save a plain text file to attach to a support request">Download Report (.txt)</button>
        <button disabled data-part="copy">Copy Report</button><button disabled data-part="json">Download JSON</button></footer>`;
    badge = document.createElement('button');
    badge.id = 'performance-badge';
    badge.hidden = true;
    badge.onclick = open;
    document.body.append(panel, badge);
    panel.onclose = () => {
      badge.hidden = !running(report);
      if (badge.hidden) {
        dismissed = report?.id;
        clearTimeout(timer);
      }
    };
    el('close').onclick = () => panel.close();
    el('stop').onclick = () => refresh('cancel');
    for (const button of panel.querySelectorAll('[data-test]')) button.onclick = () => {
      if (button.dataset.test === 'next') waitUntil = Date.now() + 600000;
      refresh(button.dataset.test);
    };
    el('copy').onclick = async () => {
      try {
        await navigator.clipboard.writeText(text(report));
      } catch {
        const area = document.createElement('textarea');
        area.value = text(report);
        panel.append(area);
        area.select();
        const ok = document.execCommand('copy');
        area.remove();
        if (!ok) { el('message').textContent = 'Select the report and copy it manually.'; return; }
      }
      el('copy').textContent = 'Copied';
      setTimeout(() => { el('copy').textContent = 'Copy Report'; }, 1800);
    };
    function download(json) {
      const file = document.createElement('a');
      const stamp = (report.created || new Date().toISOString()).slice(0, 19).replace(/:/g, '-');
      file.download = ['wangp', owner.toLowerCase(), report.mode, stamp].join('-') + (json ? '.json' : '.txt');
      const contents = json ? JSON.stringify(report, null, 2) : text(report) + '\n';
      file.href = URL.createObjectURL(new Blob([contents], {type: json ? 'application/json' : 'text/plain;charset=utf-8'}));
      file.click();
      setTimeout(() => URL.revokeObjectURL(file.href), 5000);
    }
    el('export').onclick = () => download(false);
    el('json').onclick = () => download(true);
  }
  function open() {
    if (!panel) create();
    badge.hidden = true;
    panel.style.colorScheme = document.documentElement.dataset.theme || 'light dark';
    if (!panel.open) panel.showModal();
    refresh();
  }
  document.addEventListener('click', event => {
    const btn = event.target.closest?.('[data-performance-diagnostics]');
    if (!btn) return;
    owner = btn.dataset.performanceDiagnostics === 'Soulmancer' ? 'Soulmancer' : 'Deepy';
    open();
  });
})();
