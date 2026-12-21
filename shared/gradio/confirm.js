/* Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt) */
window.wangpConfirm = function(options) {
    const opts = typeof options === "string" ? { message: options } : (options || {});
    return new Promise((resolve) => {
        const previousFocus = document.activeElement;
        const backdrop = document.createElement("div");
        backdrop.className = "wangp-confirm-backdrop";
        backdrop.setAttribute("role", "dialog");
        backdrop.setAttribute("aria-modal", "true");
        backdrop.setAttribute("aria-label", opts.title || "Confirm");
        const buttonDefs = Array.isArray(opts.buttons) && opts.buttons.length ? opts.buttons : [
            { text: opts.cancelText || "Cancel", value: false, cancel: true },
            { text: opts.confirmText || "OK", value: true, primary: true, danger: !!opts.danger }
        ];
        backdrop.innerHTML = `
            <div class="wangp-confirm-card">
                <div class="wangp-confirm-title"></div>
                <div class="wangp-confirm-message"></div>
                <form class="wangp-confirm-fields"></form>
                <div class="wangp-confirm-actions"></div>
            </div>`;
        const title = backdrop.querySelector(".wangp-confirm-title");
        const message = backdrop.querySelector(".wangp-confirm-message");
        const actions = backdrop.querySelector(".wangp-confirm-actions");
        const form = backdrop.querySelector(".wangp-confirm-fields");
        const fields = (opts.fields || []).map(def => {
            const label = document.createElement("label");
            const input = document.createElement(def.multiline ? "textarea" : "input");
            label.textContent = def.label;
            input.name = def.name;
            input.value = def.value || "";
            input.required = !!def.required;
            if (def.pattern) input.pattern = def.pattern;
            if (def.maxLength) input.maxLength = def.maxLength;
            if (def.multiline) input.rows = 3;
            label.appendChild(input);
            if (def.help) {
                const help = document.createElement("small");
                help.textContent = def.help;
                label.appendChild(help);
            }
            form.appendChild(label);
            return input;
        });
        title.textContent = opts.title || "Confirm";
        message.textContent = opts.message || "";
        let defaultButton = null;
        function finish(value) {
            document.removeEventListener("keydown", onKeyDown, true);
            backdrop.remove();
            if (previousFocus && document.contains(previousFocus)) previousFocus.focus();
            resolve(value);
        }
        function buttonValue(def) {
            return Object.prototype.hasOwnProperty.call(def, "value") ? def.value : def.text;
        }
        async function choose(def, event) {
            if (!def.cancel && fields.length && !form.reportValidity()) return;
            if (typeof def.action === "function") {
                const result = await def.action(buttonValue(def), event);
                if (result === false) return;
            }
            finish(!def.cancel && fields.length ? {value: buttonValue(def), fields: Object.fromEntries(fields.map(input => [input.name, input.value]))} : buttonValue(def));
        }
        function onKeyDown(event) {
            if (event.key === "Tab") {
                const controls = [...fields, ...actions.children].filter(element => !element.disabled);
                const index = controls.indexOf(document.activeElement);
                const next = index + (event.shiftKey ? -1 : 1);
                if (index < 0 || next < 0 || next >= controls.length) {
                    event.preventDefault();
                    controls[event.shiftKey ? controls.length - 1 : 0]?.focus();
                }
            } else if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                const cancelDef = buttonDefs.find((def) => def.cancel) || { value: false };
                finish(buttonValue(cancelDef));
            } else if (event.key === "Enter" && fields.includes(event.target) && event.target.tagName !== "TEXTAREA") {
                event.preventDefault();
                defaultButton?.click();
            }
        }
        form.addEventListener("submit", event => { event.preventDefault(); defaultButton?.click(); });
        buttonDefs.forEach((def, index) => {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = def.text || def.label || String(buttonValue(def));
            button.className = def.className || "";
            button.classList.toggle("primary", !!def.primary);
            button.classList.toggle("danger", !!def.danger);
            button.addEventListener("click", (event) => choose(def, event));
            actions.appendChild(button);
            if (def.autofocus || (!defaultButton && !def.cancel && index === buttonDefs.length - 1)) defaultButton = button;
        });
        backdrop.addEventListener("click", (event) => {
            if (event.target !== backdrop || opts.closeOnBackdrop === false) return;
            const cancelDef = buttonDefs.find((def) => def.cancel) || { value: false };
            finish(buttonValue(cancelDef));
        });
        document.addEventListener("keydown", onKeyDown, true);
        document.body.appendChild(backdrop);
        (fields[0] || defaultButton || actions.querySelector("button"))?.focus();
    });
};
