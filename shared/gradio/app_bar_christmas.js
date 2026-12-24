// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
(() => {
    if (window.WanGPChristmas) return;
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const pauseKey = 'wangp.snowPaused:' + (window.WanGPAppLaunch?.base || window.gradio_config?.root || '/');
    const height = 14, ground = height - 1;
    const banks = new Map(), flakes = [], spills = [];
    let paused = false;
    try { paused = localStorage.getItem(pauseKey) === '1'; } catch (_) { /* Browser storage is optional. */ }
    let scene, sky, mode, timer, frameMs, previousTime, meltTime = 0, arrivals = 0;
    let spillTimer;

    // One height per horizontal pixel. Only an impact can raise the surface.
    function settle(bank, x, radius, area) {
        const spread = 5 + radius * 2.5;
        // A clump transfers the snow removed at the click. The rounded profile
        // below has area 16/15 * spread at unit height.
        const rise = area === undefined ? 1 + radius * .55 : area * 15 / (16 * spread);
        for (let i = Math.max(0, Math.ceil(x - spread)); i <= Math.min(bank.width, x + spread); i++) {
            const distance = (i - x) / spread;
            const added = rise * (1 - distance * distance) ** 2;
            const room = bank.limit - bank.depth[i];
            bank.depth[i] += area === undefined ? added * room / bank.limit : Math.min(room, added);
        }
        bank.dirty = true;
    }

    // Melt on the snowfall clock only. The constant term lets thin patches disappear.
    function melt(bank, seconds) {
        for (let i = 0; i < bank.depth.length; i++) {
            const h = bank.depth[i];
            if (h <= 0) continue;
            bank.depth[i] = Math.max(0, h - (.2 * h + .25) * seconds / 45);
            bank.dirty = true;
        }
    }

    function paint(bank) {
        const path = new Path2D();
        path.moveTo(0, ground);
        for (let i = 0; i <= bank.width; i++) path.lineTo(i, ground - bank.depth[i]);
        path.lineTo(bank.width, ground);
        // All gallery tabs share the same drift.
        for (const ctx of bank.contexts) {
            ctx.clearRect(0, 0, bank.width, height);
            ctx.fill(path);
        }
        bank.dirty = false;
    }

    function makeCanvas(target, width) {
        const canvas = document.createElement('canvas');
        canvas.className = 'wangp-snow';
        canvas.setAttribute('aria-hidden', 'true');
        // Forms clip their contents. Place their snow on the containing row.
        (target.classList.contains('form') ? target.parentElement : target).append(canvas);
        const scale = Math.min(2, window.devicePixelRatio);
        canvas.width = Math.round(width * scale);
        canvas.height = Math.round(height * scale);
        const ctx = canvas.getContext('2d');
        ctx.scale(canvas.width / width, canvas.height / height);
        const snow = ctx.createLinearGradient(0, ground - 2, 0, ground);
        snow.addColorStop(0, '#fff');
        snow.addColorStop(.65, '#f6f7fa');
        snow.addColorStop(1, '#c5c9d0');
        ctx.fillStyle = snow;
        return ctx;
    }

    function removeStrip(bank) {
        bank.control?.removeEventListener('click', bank.click, true);
        for (const ctx of bank.contexts) ctx.canvas.remove();
    }

    function strip(key, targets, limit, plane, control, sizeFrom) {
        // A hidden preset button can be sized from its visible counterpart.
        // Its own canvas only becomes a landing edge when the button appears.
        const target = targets.find(node => node?.offsetWidth) || sizeFrom;
        const measuredWidth = target?.offsetWidth;
        if (!measuredWidth) return;
        const width = Math.max(14, measuredWidth);
        let bank = banks.get(key);
        if (!bank || !bank.contexts[0].canvas.isConnected || bank.width !== width || bank.control !== control) {
            const depth = new Float32Array(width + 1);
            if (bank) {
                for (let i = 0; i <= width; i++) depth[i] = bank.depth[Math.round(i * bank.width / width)];
                removeStrip(bank);
            }
            const contexts = targets.map(node => makeCanvas(node, width));
            bank = {width, limit, plane, depth, contexts, control};
            banks.set(key, bank);
            if (control) {
                // Capture before the dropdown or tab changes the visible panel.
                bank.click = event => shedSnow(key, bank, event);
                control.addEventListener('click', bank.click, true);
            }
            if (plane && reducedMotion.matches && !depth.some(Boolean)) {
                for (let x = 10; x < width; x += 19) settle(bank, x + 7 * Math.sin(x), 2);
            }
            paint(bank);
        }
        if (target.classList.contains('form')) {
            const canvas = bank.contexts[0].canvas;
            canvas.style.left = target.offsetLeft + 'px';
            canvas.style.width = width + 'px';
        }
    }

    function attachSettings(settings) {
        if (!settings) return;
        strip('settings', [settings], 10, .69, settings);
        const filters = settings.parentElement.querySelectorAll('button.wangp-lset-filter');
        filters.forEach((button, i) => strip('tool:settings:' + i, [button], 5, .69, button, filters[0]));
    }

    function attachPresets(column) {
        if (!column) return;
        const actions = column.querySelectorAll(':scope > .row:first-child > button');
        // Foreground flakes pass the picker and then the first row of buttons.
        actions.forEach((button, i) => strip('preset-action:' + i, [button], 7, .86, button));
        // The last row also contains the confirmation and cancel buttons.
        for (const button of column.querySelectorAll(':scope > .row:last-child > button')) {
            const label = button.textContent.trim();
            if (label === 'Save' || label === 'Delete') strip('preset-action:' + label, [button], 5, .97, button, actions[0]);
        }
        // The advanced and wizard prompt fields share one drift in this form.
        const form = column.parentElement.closest('.column');
        if (form) strip('prompts', [...form.querySelectorAll(':scope > .wangp-prompt-tools-stack')], 6, 0);
    }

    function attach() {
        const bar = scene.closest('.app-bar');
        // The closer a flake is to the viewer, the more rows it passes in front of.
        for (const label of bar.querySelectorAll('.app-bar-apps .app-bar-label')) {
            const link = label.closest('.app-bar-link');
            if (link.style.visibility !== 'hidden') strip('app:' + link.dataset.appRoute, [label], 8, .42, link);
        }
        const tabs = bar.closest('#wangp-app-bar').nextElementSibling;
        // Plane zero catches loose powder only. The main tab can stay mounted
        // offscreen while a different app shows its first row of controls.
        const active = tabs.querySelector(':scope > .tab-wrapper button[aria-selected="true"]');
        if (active && active.dataset.tabId !== 'media_gen') {
            const panel = document.getElementById(active.getAttribute('aria-controls'));
            const row = panel?.querySelector('.row:has(button, input), .wangp-addon-web-view');
            strip('panel:' + active.dataset.tabId, [row], 8, 0);
            return;
        }
        const models = tabs.querySelector('#family_list')?.parentElement;
        const settings = tabs.querySelector('.wangp-lset-picker > .form');
        const generate = tabs.querySelector('.wangp-settings-actions > button:has(+ #wangp-generate-current-actions)');
        strip('models', [models], 10, .55, models?.parentElement);
        // On narrow layouts the tools wrap below the dropdowns.
        for (const button of tabs.querySelectorAll('.wangp-model-selector-tool')) {
            strip('tool:model:' + button.id, [button], 5, .69, button);
        }
        attachSettings(settings);
        attachPresets(settings?.closest('.column')?.nextElementSibling);
        strip('status', [tabs.querySelector('.column:has(> #wangp-gallery-tabs)')], 10, .69);
        strip('gallery', [...tabs.querySelectorAll('#wangp-gallery-tabs > .tabitem > .column')], 11, .83,
            tabs.querySelector('#wangp-gallery-tabs > .tab-wrapper'));
        strip('generate', [generate], 8, 1, generate);
    }

    function landingEdges() {
        // Changing model families can add or remove filters beside the picker.
        const settings = banks.get('settings');
        const width = settings?.control.offsetWidth;
        if (width && width !== settings.width) attachSettings(settings.control);
        const edges = [];
        for (const [key, bank] of banks) {
            for (const ctx of bank.contexts) {
                const rect = ctx.canvas.getBoundingClientRect();
                if (!rect.width || rect.right <= 0 || rect.left >= innerWidth || rect.bottom < 0 || rect.top > innerHeight) continue;
                if (ctx.canvas.closest('.app-bar-link')?.style.visibility === 'hidden') continue;
                edges.push({key, bank, rect});
                break;
            }
        }
        return edges.sort((a, b) => a.rect.bottom - b.rect.bottom);
    }

    function paintChanges(edges) {
        for (const {bank} of edges) if (bank.dirty) paint(bank);
    }

    function shedSnow(key, bank, event) {
        if (!sky || paused || reducedMotion.matches || event.target.closest('.options[role="listbox"]')) return;
        if (key === 'gallery' && !event.target.closest('[role="tab"]')) return;
        const canvas = bank.contexts.find(ctx => ctx.canvas.offsetWidth)?.canvas;
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        // A filter change affects all three dropdowns. A direct click only affects its field.
        let field = bank.control, filterChange = false;
        if (key === 'models') {
            const group = field.querySelector('#family_list')?.parentElement;
            filterChange = !!event.target.closest('[data-model-output-filter][aria-pressed="false"]');
            field = filterChange ? group : group?.contains(event.target) && event.target.closest('.block');
        }
        if (!field) return;
        const bounds = field.getBoundingClientRect();
        const scale = bank.width / rect.width;
        const center = event.detail && !filterChange ? event.clientX : bounds.left + bounds.width / 2;
        const hit = Math.max(0, Math.min(bank.width, (center - rect.left) * scale));
        const presetAction = key.startsWith('preset-action:');
        const full = key === 'generate' || presetAction || key.startsWith('tool:');
        if (filterChange) {
            for (const node of [field, canvas]) {
                node.animate({translate: ['-2px', '2px', '-1px', '1px', '0px']}, {duration: 200, easing: 'steps(4, end)'});
            }
        }
        const reach = filterChange ? bank.width : Math.min(140, bounds.width * scale * .9);
        const first = full ? 0 : Math.max(0, Math.ceil((bounds.left - rect.left) * scale), Math.floor(hit - reach));
        const last = full ? bank.width : Math.min(bank.width, Math.floor((bounds.right - rect.left) * scale), Math.ceil(hit + reach));
        if (last <= first || !bank.depth.subarray(first, last + 1).some(Boolean)) return;
        const page = sky.getBoundingClientRect();
        const origin = rect.bottom - 1 - page.top;
        const pieces = [];
        const slice = filterChange ? 7 : 3;
        const strength = filterChange ? .28 : .85;
        for (let x = first; x < last; x += slice) {
            // Sum the actual loss across each slice, including thin patches at the edges.
            const end = Math.min(x + slice, last);
            let area = 0, base = 0;
            for (let i = x; i < end; i++) {
                const distance = (i - hit) / reach;
                const depth = bank.depth[i] * (full ? 1 : strength * Math.max(0, 1 - distance * distance) ** 2);
                bank.depth[i] -= depth;
                area += depth;
                base += bank.depth[i];
            }
            if (!area) continue;
            const bottom = origin - base / (end - x);
            pieces.push({
                startX: rect.left - page.left + (x + end) / (2 * scale), bottom, y: bottom,
                area: area / scale, radius: Math.sqrt(area / (scale * Math.PI)),
                delay: .13 * Math.abs(x - hit) / (last - first),
                vx: Math.sign(x - hit) * (42 * Math.random() - 6),
                vy: 10 + 56 * Math.random(),
            });
        }
        if (full) bank.depth[last] = 0;
        paint(bank);
        if (!pieces.length) return;
        // Switching preset filters or advanced mode can reveal another row since layout.
        if (key === 'settings') attachPresets(field.closest('.column')?.nextElementSibling);
        if (presetAction) attachPresets(field.closest('.column'));
        const sheet = document.createElement('canvas');
        sheet.className = 'wangp-snow-spill';
        sky.append(sheet);
        spills.push({key, origin, pieces, ctx: sheet.getContext('2d'), start: performance.now()});
        if (spills.length === 1) drop();
    }

    // Only draw the narrow band occupied by this shower, even for long drops.
    function drawSpill(ctx, pieces) {
        let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
        for (const piece of pieces) {
            left = Math.min(left, piece.x);
            right = Math.max(right, piece.x);
            top = Math.min(top, piece.y);
            bottom = Math.max(bottom, piece.y);
        }
        left = Math.floor(left) - 5;
        top = Math.floor(top) - 10;
        const canvas = ctx.canvas;
        const scale = Math.min(2, window.devicePixelRatio);
        const width = Math.ceil((right - left + 5) / 64) * 64;
        const bandHeight = Math.ceil((bottom - top + 5) / 64) * 64;
        if (canvas.width < width * scale || canvas.height < bandHeight * scale || !canvas.style.width) {
            canvas.width = Math.ceil(width * scale);
            canvas.height = Math.ceil(bandHeight * scale);
            canvas.style.width = width + 'px';
            canvas.style.height = bandHeight + 'px';
            ctx.scale(scale, scale);
            ctx.fillStyle = '#fff';
        }
        canvas.style.transform = `translate(${left}px, ${top}px)`;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (const piece of pieces) {
            ctx.globalAlpha = piece.opacity;
            ctx.beginPath();
            ctx.arc(piece.x - left, piece.y - top - piece.radius, piece.radius, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    function drop() {
        const now = performance.now(), page = sky.getBoundingClientRect(), edges = landingEdges();
        for (let i = spills.length - 1; i >= 0; i--) {
            const spill = spills[i];
            const elapsed = (now - spill.start) / 1000;
            spill.pieces = spill.pieces.filter(piece => {
                const t = Math.max(0, elapsed - piece.delay);
                const before = piece.y + page.top;
                piece.x = piece.startX + piece.vx * t;
                piece.y = piece.bottom + 250 * t * t - piece.vy * t;
                const x = piece.x + page.left, y = piece.y + page.top;
                piece.opacity = Math.max(.45, 1 - 2 * t);
                // Sweep the whole distance since the last frame so fast clumps
                // cannot skip a thin edge. Never catch on the source row.
                for (const {key, bank, rect} of edges) {
                    const base = rect.bottom - 1;
                    if (key === spill.key || base <= spill.origin + page.top + 2 || before > base) continue;
                    if (x < rect.left + 2 || x > rect.right - 2) continue;
                    const localX = (x - rect.left) * bank.width / rect.width;
                    const surface = base - bank.depth[Math.round(localX)];
                    if (y >= surface) {
                        settle(bank, localX, piece.radius, piece.area * bank.width / rect.width);
                        return false;
                    }
                    piece.opacity = Math.max(piece.opacity, .95 - (surface - y) / 60);
                }
                return y < innerHeight + 8 && piece.y < page.height + 8 && x >= 0 && x < innerWidth;
            });
            if (spill.pieces.length) drawSpill(spill.ctx, spill.pieces);
            else {
                spill.ctx.canvas.remove();
                spills.splice(i, 1);
            }
        }
        paintChanges(edges);
        if (spills.length) spillTimer = setTimeout(drop, 50);
    }

    function spawn(page, age) {
        const node = document.createElement('i');
        const star = Math.random() < .28;
        const radius = star ? 3.8 : 1 + Math.random() * 1.05;
        if (star) node.className = 'star';
        node.style.width = node.style.height = 2 * radius + 'px';
        const flake = {
            node, radius, plane: Math.random(), x: Math.random() * page.width, y: -page.top - radius,
            phase: Math.random() * Math.PI * 2, speed: 20 + 10 * Math.random(),
        };
        advance(flake, age, [], 0, page);
        sky.append(node);
        flakes.push(flake);
    }

    function advance(flake, seconds, edges, menuTop, page) {
        const {node, radius, plane} = flake;
        // Sprites scroll natively with the page. Test collisions in viewport
        // coordinates so sticky controls and ordinary rows use the same path.
        const before = flake.y + page.top + radius;
        flake.phase += seconds * .95;
        flake.x += 6 * Math.sin(flake.phase) * seconds;
        flake.y += flake.speed * seconds;
        const bottom = flake.y + page.top + radius, screenX = flake.x + page.left;
        if (bottom < 0 || bottom - 2 * radius > innerHeight || flake.x < -radius || flake.x > page.width + radius) return false;

        // Keep text and controls legible. A flake brightens just before it lands.
        let opacity = bottom - radius < menuTop ? .64 : .30;
        for (const {bank, rect} of edges) {
            if (plane > bank.plane || screenX < rect.left + 5 || screenX > rect.right - 5) continue;
            const x = (screenX - rect.left) * bank.width / rect.width;
            const surface = rect.bottom - 1 - bank.depth[Math.round(x)];
            if (before > surface) continue;
            if (bottom >= surface) {
                settle(bank, x, radius);
                return false;
            }
            opacity = Math.max(opacity, .9 - (surface - bottom) / 30);
        }
        node.style.opacity = opacity;
        node.style.transform = `translate(${(flake.x - radius).toFixed(1)}px, ${(flake.y - radius).toFixed(1)}px)`;
        return true;
    }

    function frame() {
        if (!scene.isConnected) return stop();
        if (!christmasEnabled()) return disable();
        const now = performance.now();
        const seconds = Math.min(.5, (now - previousTime) / 1000);
        previousTime = now;

        // Read all landing positions together before moving any sprites. The same
        // coordinates work after scrolling, switching players or reflowing text.
        const page = sky.getBoundingClientRect();
        const menuTop = scene.closest('.app-bar').getBoundingClientRect().top;
        const edges = landingEdges();
        for (let i = flakes.length - 1; i >= 0; i--) {
            if (!advance(flakes[i], seconds, edges, menuTop, page)) {
                flakes[i].node.remove();
                flakes.splice(i, 1);
            }
        }
        // Generation closes the supply at the top. Existing flakes keep their
        // trajectories until they hit a drift or leave the viewport.
        const idle = window.WanGPGenerationState?.busy === false;
        if (idle) {
            const rate = Math.min(9, Math.max(1.5, page.width / 275));
            arrivals += rate * seconds;
            while (arrivals >= 1) {
                arrivals--;
                if (flakes.length < 88) spawn(page, arrivals / rate);
            }
            meltTime += seconds;
        }
        if (meltTime >= 4) {
            for (const {bank} of edges) melt(bank, meltTime);
            meltTime = 0;
        }
        paintChanges(edges);
        if (!idle && !flakes.length && !spills.length) return stop();
        timer = setTimeout(frame, frameMs);
    }

    function christmasEnabled() {
        return mode === 'always' || (mode === 'december' && new Date().getMonth() === 11);
    }
    function stop() {
        clearTimeout(timer);
        clearTimeout(spillTimer);
        spills.length = 0;
        timer = undefined;
        flakes.length = 0;
        sky?.remove();
        sky = null;
    }
    function disable() {
        stop();
        scene.closest('.app-bar')?.classList.remove('christmas');
        scene.remove();
        scene = null;
        for (const bank of banks.values()) removeStrip(bank);
        banks.clear();
        meltTime = 0;
    }
    function sync() {
        if (!scene) return;
        if (paused || document.hidden || document.fullscreenElement || reducedMotion.matches ||
            document.documentElement.classList.contains('wangp-addon-fullscreen-open')) return stop();
        if (sky || window.WanGPGenerationState?.busy !== false) return;
        sky = document.createElement('div');
        sky.className = 'wangp-snowfall';
        sky.setAttribute('aria-hidden', 'true');
        scene.closest('.gradio-container').append(sky);
        frameMs = Number(getComputedStyle(scene).getPropertyValue('--wangp-snow-frame-ms')) || 400;
        arrivals = 1;
        previousTime = performance.now();
        frame();
    }
    function updateSwitch() {
        if (!scene) return;
        const button = scene.querySelector('.snow-switch');
        button.disabled = reducedMotion.matches;
        button.setAttribute('aria-checked', String(!paused && !button.disabled));
        button.title = button.disabled ? 'Snowfall paused for reduced motion' : paused ? 'Resume snowfall' : 'Pause snowfall';
    }
    function toggleSnow() {
        paused = !paused;
        try { localStorage.setItem(pauseKey, paused ? '1' : '0'); } catch (_) { /* Keep this page's choice. */ }
        updateSwitch();
        sync();
    }
    function layout(setting, viewport, space) {
        mode = setting;
        if (!christmasEnabled()) {
            if (scene) disable();
            return;
        }
        if (scene?.parentElement !== viewport) {
            viewport.closest('.app-bar').classList.add('christmas');
            viewport.insertAdjacentHTML('beforeend', document.getElementById('wangp-christmas').textContent);
            scene = viewport.lastElementChild;
            scene.querySelector('.snow-switch').addEventListener('click', toggleSnow);
            updateSwitch();
        }
        // Crop at the breaks between the cabin, tree and snowman. Never displace a link.
        const width = [204, 104, 48].find(size => size <= space);
        scene.hidden = !width;
        if (width) scene.style.width = width + 'px';
        attach();
        sync();
    }
    window.WanGPChristmas = {layout};
    window.addEventListener('storage', event => {
        if (event.key !== pauseKey) return;
        paused = event.newValue === '1';
        updateSwitch();
        sync();
    });
    window.addEventListener('wangp-generation-busy-change', () => {
        if (scene && !window.WanGPGenerationState.busy) attach();
        sync();
    });
    document.addEventListener('visibilitychange', sync);
    document.addEventListener('fullscreenchange', sync);
    reducedMotion.addEventListener('change', () => { updateSwitch(); sync(); });
})();
