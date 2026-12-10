// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Live pictures over WebSockets: the enlarged view of a live gallery item (its file wangp_live_<id>.jpg) and a camera's preview in the
// Control Video input (an image with data-wangp-ws) take their frames from a WebSocket once their first picture has loaded. An HTTP
// stream would hold one of the 6 connections Chrome shares between all the pages of a server: with a few WanGP tabs open, the gallery's
// thumbnails and the stream itself then waited for ever. Images are found from their load events (captured on the document), no observer.
// A stream whose model takes live instructions (its handler's model def "live_controls", shared.utils.live_stream) shows a Directions
// panel over its enlarged view: instructions with a duration and their reference images, sent to the running model.
(() => {
    if (window.__wangpLiveMedia) return;
    window.__wangpLiveMedia = true;
    const sockets = new WeakMap();
    const drafts = new Map();  // stream id -> the panel's rows and added images, kept while the gallery re-renders the view
    const LIVE = /wangp_live_([0-9a-f]{32})\.jpg/;
    const API = "/gradio_api";

    function socketPath(img) {
        if (img.dataset.wangpWs) return img.dataset.wangpWs;
        const match = LIVE.exec(img.getAttribute("src") || "");
        if (!match || img.closest(".thumbnail-item")) return null;  // thumbnails keep their still picture
        return `${API}/wangp_stream_ws/${match[1]}`;
    }

    function attach(img, path) {
        const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`);
        socket.binaryType = "blob";
        const id = path.split("/").pop();
        const state = {socket, shown: null, panel: null};
        sockets.set(img, state);
        state.detach = (ended) => {
            if (sockets.get(img) !== state) return;
            sockets.delete(img);
            delete img.dataset.wangpLive;
            if (state.panel) state.panel.remove();
            if (state.audio) state.audio.stop();
            if (ended) drafts.delete(id);
            socket.close();
        };
        if (!img.dataset.wangpWs) {
            img.dataset.wangpLive = "1";  // the gallery's LIVE badge (its src becomes a blob URL)
            openControls(img, state, id);
        }
        socket.onclose = () => state.detach(true);  // the stream ended: the last picture stays until the page replaces it
        socket.onmessage = (event) => {
            if (typeof event.data === "string") {  // the time of the next frame (streams whose live view plays their audio)
                state.time = JSON.parse(event.data).t;
                return;
            }
            if (!img.isConnected || (state.shown && img.src !== state.shown)) {  // the page removed the image or shows something else in it
                state.detach(false);
                return;
            }
            const url = URL.createObjectURL(event.data);
            img.src = url;
            if (state.shown) URL.revokeObjectURL(state.shown);
            state.shown = url;
            if (state.audio && state.time !== undefined) state.audio.frame(state.time);
        };
    }

    // ------------------------------------------------------------------------------------------------------------ live audio

    function liveAudio(url, offset) {
        // The stream's audio played with the frames shown: started at the first frame's time, moved back in step when it drifts by more
        // than a quarter of a second, paused while no frame comes (a generation slower than real time plays its sound in pieces).
        const audio = new Audio(url);
        audio.preload = "auto";
        let idle = null;
        return {
            frame(t) {
                const target = t - offset;
                clearTimeout(idle);
                idle = setTimeout(() => audio.pause(), 400);
                if (target < 0) return;
                if (audio.paused || Math.abs(audio.currentTime - target) > 0.25) audio.currentTime = target;
                if (audio.paused) audio.play().catch(() => {});
            },
            stop() {
                clearTimeout(idle);
                audio.pause();
                audio.removeAttribute("src");
            },
        };
    }

    // ------------------------------------------------------------------------------------------------------------ Directions panel

    function style() {
        if (document.getElementById("wangp-live-controls-style")) return;
        const css = document.createElement("style");
        css.id = "wangp-live-controls-style";
        css.textContent = `
.wangp-live-panel{position:absolute;left:8px;bottom:8px;z-index:20;width:min(520px,calc(100% - 16px));font-size:13px;color:var(--body-text-color);text-align:left}
.wangp-live-panel>.wangp-live-toggle{border:1px solid var(--border-color-primary);background:var(--background-fill-primary);color:var(--body-text-color);border-radius:6px;padding:4px 10px;cursor:pointer;opacity:.92}
.wangp-live-card{margin-top:6px;background:var(--background-fill-primary);border:1px solid var(--border-color-primary);border-radius:8px;padding:8px;max-height:60vh;overflow:auto;box-shadow:0 4px 16px rgba(0,0,0,.25)}
.wangp-live-card[hidden]{display:none}
.wangp-live-row{border-bottom:1px solid var(--border-color-primary);padding:6px 0;display:flex;flex-direction:column;gap:4px}
.wangp-live-row textarea{width:100%;min-height:38px;resize:vertical;background:var(--input-background-fill);color:var(--body-text-color);border:1px solid var(--border-color-primary);border-radius:4px;padding:4px;font:inherit;box-sizing:border-box}
.wangp-live-line{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.wangp-live-line input[type=range]{flex:1;min-width:120px}
.wangp-live-refs{display:flex;gap:4px;flex-wrap:wrap}
.wangp-live-panel .wangp-live-refs img{width:44px!important;height:44px!important;min-width:0!important;max-width:44px!important;max-height:44px!important;object-fit:cover!important;position:static!important;border-radius:4px;border:2px solid transparent;cursor:pointer;opacity:.55}
.wangp-live-panel .wangp-live-refs img.selected{border-color:var(--color-accent);opacity:1}
.wangp-live-actions{display:flex;gap:6px;align-items:center;margin-top:6px;flex-wrap:wrap}
.wangp-live-actions button,.wangp-live-row button{border:1px solid var(--border-color-primary);background:var(--button-secondary-background-fill);color:var(--button-secondary-text-color);border-radius:4px;padding:2px 8px;cursor:pointer}
.wangp-live-actions .wangp-live-send{background:var(--button-primary-background-fill);color:var(--button-primary-text-color)}
.wangp-live-status{opacity:.8;font-size:12px}`;
        document.head.appendChild(css);
    }

    function element(tag, props = {}) {
        return Object.assign(document.createElement(tag), props);
    }

    async function openControls(img, state, id) {
        let info;
        try {
            const response = await fetch(`${API}/wangp_live_controls/${id}`, {credentials: "same-origin"});
            info = response.ok ? await response.json() : {};
        } catch (error) {
            return;
        }
        if (sockets.get(img) !== state) return;
        if (info.audio) state.audio = liveAudio(info.audio.url, info.audio.offset);
        const spec = info.controls && info.controls.instructions;
        if (!spec || !img.parentElement) return;
        style();
        const draft = drafts.get(id) || {rows: [], added: [], open: false, status: ""};
        drafts.set(id, draft);
        const blank = () => ({text: "", seconds: spec.seconds.default, refs: []});
        if (!draft.rows.length) draft.rows.push(blank());
        const references = info.references || [];
        const maxRefs = spec.max_references || 0;
        const panel = element("div", {className: "wangp-live-panel"});
        const toggle = element("button", {className: "wangp-live-toggle", textContent: spec.label || "Directions",
                                          title: spec.help || "Tell the model what happens next, part by part, while it generates"});
        const card = element("div", {className: "wangp-live-card", hidden: !draft.open});
        toggle.onclick = () => { draft.open = card.hidden; card.hidden = !draft.open; };
        panel.append(toggle, card);
        const host = img.parentElement;
        if (getComputedStyle(host).position === "static") host.style.position = "relative";
        host.appendChild(panel);
        state.panel = panel;

        function chips(row) {
            const box = element("div", {className: "wangp-live-refs"});
            const all = [...references.map((url, index) => ({url, ref: index + 1})), ...draft.added.map((url, index) => ({url, ref: -(index + 1)}))];
            for (const {url, ref} of all) {
                const chip = element("img", {src: url, title: `${ref > 0 ? `Reference image ${ref}` : "Image added for these instructions"}: click to use it in this instruction (none selected: the reference images in use stay)`});
                chip.classList.toggle("selected", row.refs.includes(ref));
                chip.onclick = () => {
                    const at = row.refs.indexOf(ref);
                    if (at >= 0) row.refs.splice(at, 1);
                    else if (row.refs.length < maxRefs) row.refs.push(ref);
                    render();
                };
                box.appendChild(chip);
            }
            return box;
        }

        async function send(button) {
            const rows = draft.rows.filter((row) => row.text.trim());
            if (!rows.length) return;
            button.disabled = true;
            try {
                const response = await fetch(`${API}/wangp_live_instruct/${id}`, {
                    method: "POST", credentials: "same-origin", headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({instructions: rows.map((row) => ({text: row.text, seconds: row.seconds, refs: row.refs})), images: draft.added}),
                });
                const result = await response.json();
                if (!response.ok) throw new Error(result.detail || response.statusText);
                references.push(...draft.added);  // the added images now have positions of their own: the next instructions can pick them
                draft.added = [];
                draft.rows = [blank()];
                draft.status = `Sent ${result.accepted} instruction${result.accepted > 1 ? "s" : ""}: from the next part of the video`;
            } catch (error) {
                draft.status = `Not sent: ${error.message}`;
            }
            render();
        }

        function render() {
            card.replaceChildren();
            draft.rows.forEach((row, index) => {
                const box = element("div", {className: "wangp-live-row"});
                const text = element("textarea", {placeholder: spec.placeholder || "What happens next", value: row.text});
                text.oninput = () => { row.text = text.value; };
                const line = element("div", {className: "wangp-live-line"});
                const slider = element("input", {type: "range", min: spec.seconds.min, max: spec.seconds.max, step: spec.seconds.step, value: row.seconds,
                                                 title: "How long this instruction lasts (the last one lasts until the next ones)"});
                const value = element("span", {textContent: `${Number(row.seconds).toFixed(1)} s`});
                slider.oninput = () => { row.seconds = Number(slider.value); value.textContent = `${row.seconds.toFixed(1)} s`; };
                line.append(slider, value);
                if (draft.rows.length > 1) {
                    const remove = element("button", {textContent: "×", title: "Remove this instruction"});
                    remove.onclick = () => { draft.rows.splice(index, 1); render(); };
                    line.appendChild(remove);
                }
                box.append(text, line);
                if (maxRefs) box.appendChild(chips(row));
                card.appendChild(box);
            });
            const actions = element("div", {className: "wangp-live-actions"});
            const add = element("button", {textContent: "+", title: "Add an instruction after the others"});
            add.onclick = () => { draft.rows.push(blank()); render(); };
            actions.appendChild(add);
            if (maxRefs) {
                const upload = element("button", {textContent: "+ Image", title: "Add a reference image the instructions can pick"});
                upload.onclick = () => {
                    const input = element("input", {type: "file", accept: "image/*"});
                    input.onchange = () => {
                        const file = input.files && input.files[0];
                        if (!file) return;
                        const reader = new FileReader();
                        reader.onload = () => { draft.added.push(reader.result); render(); };
                        reader.readAsDataURL(file);
                    };
                    input.click();
                };
                actions.appendChild(upload);
            }
            const sendButton = element("button", {className: "wangp-live-send", textContent: "Send", title: "Send these instructions to the running generation"});
            sendButton.onclick = () => send(sendButton);
            actions.append(sendButton, element("span", {className: "wangp-live-status", textContent: draft.status}));
            card.appendChild(actions);
        }
        render();
    }

    document.addEventListener("load", (event) => {
        const img = event.target;
        // stream frames (blob URLs); a camera preview starts from a blank data: picture (data-wangp-ws), the panel's data: thumbnails get no socket
        if (!(img instanceof HTMLImageElement) || img.src.startsWith("blob:")) return;
        const state = sockets.get(img);
        if (state) {
            if (img.src === state.shown) return;  // one of its own frames
            state.detach(false);  // the page put another picture in this image
        }
        const path = socketPath(img);
        if (path) attach(img, path);
    }, true);
})();
