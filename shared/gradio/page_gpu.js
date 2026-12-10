// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Adds the class wangp-gpu-page to <html> when the browser draws the page with a GPU. Each new picture a page shows takes GPU time
// from a running generation, about four times less when the browser itself draws with the GPU: the indicators that move for as long
// as the GPU works (status dots, spinners, progress bars without a total) then show 10 pictures a second instead of 2.5.
(() => {
    const gl = document.createElement('canvas').getContext('webgl', { failIfMajorPerformanceCaveat: true });
    if (!gl) return;
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    const renderer = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    if (!/swiftshader|llvmpipe|softpipe|software|basic render/i.test(renderer)) document.documentElement.classList.add('wangp-gpu-page');
})();
