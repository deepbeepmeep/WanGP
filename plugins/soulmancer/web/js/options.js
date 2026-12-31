// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Only browser preferences. Character choices live in the avatar definition.
// Run before either options or the initial activity is read. A newer choice always wins.
for (const name of ['optional', 'theme', 'activity', 'advice']) {
  try {
    const old = 'av.' + name, current = 'soulmancer.' + name;
    const value = localStorage.getItem(old);
    if (value === null) continue;
    if (localStorage.getItem(current) === null) {
      localStorage.setItem(current, name === 'activity' && value === 'chat' ? 'avatar' : value);
    }
    localStorage.removeItem(old);
  } catch { /* Storage may be disabled or full. Leave the old preference for a retry. */ }
}

const key = 'soulmancer.optional';
const defaults = { speculativeReplies: true };
const switches = ['soften', 'speculativeReplies', 'cancel', 'timing', 'adaptiveLength', 'wav', 'subtitles', 'clean'];
export const micModes = { manual: 'Manual', listen: 'Auto Listen', interrupt: 'Auto + Interrupt' };
export const endpoints = { '': 'Standard (660 ms)', adaptive: 'Adaptive', quick: 'Quick (440 ms)', patient: 'Patient (1 s)' };
export const thinkingDelays = { '0': 'Immediately', '250': 'Up to 250 ms', '500': 'Up to 500 ms', '1000': 'Up to 1 s', '2000': 'Up to 2 s', '5000': 'Up to 5 s' };

function preferences(values) {
  const result = {};
  // Store only overrides, including an explicit opt-out for a default-on switch.
  for (const id of switches) {
    if (typeof values[id] === 'boolean' && values[id] !== !!defaults[id]) result[id] = values[id];
  }
  if (values.micMode === 'listen' || values.micMode === 'interrupt') result.micMode = values.micMode;
  if (values.endpoint && Object.hasOwn(endpoints, values.endpoint)) result.endpoint = values.endpoint;
  if (values.backgroundVoices === 'off' || values.backgroundVoices === 'strong') result.backgroundVoices = values.backgroundVoices;
  if (Object.hasOwn(thinkingDelays, values.thinkingDelay) && values.thinkingDelay !== '0') result.thinkingDelay = values.thinkingDelay;
  if (values.interruption === 'sustained' || values.interruption === 'gaps') result.interruption = values.interruption;
  else if (values.interruption == null && values.briefSounds === true) result.interruption = 'sustained';
  return result;
}

function read() {
  try { return preferences(JSON.parse(localStorage.getItem(key) || '{}')); }
  catch { return {}; }
}

export const options = { ...defaults, ...read() };
export const delivery = () => options.adaptiveLength ? 'adaptive' : '';

export function saveOptions(draft) {
  const values = preferences(draft);
  const next = { ...defaults, ...values };
  if (JSON.stringify(options) === JSON.stringify(next)) return;
  if (Object.keys(values).length) localStorage.setItem(key, JSON.stringify(values));
  else localStorage.removeItem(key);
  // The microphone holds a reference to this object.
  for (const id of Object.keys(options)) delete options[id];
  Object.assign(options, next);
}

export function bindOptions(root, draft) {
  for (const input of root.querySelectorAll('[data-option]')) {
    const id = input.dataset.option;
    if (input.type === 'checkbox') input.checked = !!draft[id];
    else input.value = draft[id] ?? input.options[0].value;
    input.onchange = () => { draft[id] = input.type === 'checkbox' ? input.checked : input.value; };
  }
}
