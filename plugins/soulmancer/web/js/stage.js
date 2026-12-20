// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// One-shot stage choreography. The live canvases move with their seats. No extra frame
// copies, timers or per-frame layout, and no dependency on the speech clock.
const cards = stage => [...stage.querySelectorAll(':scope > .seat, :scope > .media-card')];
const box = seat => seat.querySelector('.tile') || seat;
const measure = stage => new Map(cards(stage).map(seat => [seat, box(seat).getBoundingClientRect()]));

export function changeStage(stage, motion, update) {
  if (motion === 'off' || !stage.animate || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    update();
    return;
  }
  const manga = motion === 'manga', bounds = stage.getBoundingClientRect();
  const old = measure(stage);
  update();
  const next = measure(stage);
  const side = rect => rect.left + rect.width / 2 < bounds.left + bounds.width / 2 ? -1 : 1;
  for (const [seat, rect] of old) {
    if (next.has(seat) || !rect.width || seat.isConnected) continue;
    // Keep only the departing picture. Its WebSocket and audio have already stopped.
    const picture = box(seat), edge = side(rect);
    picture.removeAttribute('id');
    picture.removeAttribute('data-avatar');
    picture.classList.remove('media-card');
    picture.classList.add('departing');
    picture.inert = true;
    Object.assign(picture.style, {left:rect.left-bounds.left+'px', top:rect.top-bounds.top+'px',
      width:rect.width+'px', height:rect.height+'px'});
    stage.append(picture);
    const exit = picture.animate([
      {opacity:1, transform:'none'},
      {opacity:0, transform:manga ? `translate(${edge*33}%, -9%) rotate(${edge*10}deg) scale(1.38)`
        : `translateX(${edge*12}%) scale(.93)`}
    ], {duration:manga ? 215 : 250, fill:'forwards', easing:'cubic-bezier(.36,0,.68,.4)'});
    exit.onfinish = exit.oncancel = () => picture.remove();
  }
  for (const [seat, rect] of next) {
    if (!rect.width) continue;
    const before = old.get(seat);
    if (before?.width) {
      const dx = before.left + before.width/2 - rect.left - rect.width/2;
      const dy = before.top + before.height/2 - rect.top - rect.height/2;
      if (Math.abs(dx) + Math.abs(dy) + Math.abs(before.width-rect.width) < 1) continue;
      seat.animate([{transform:`translate(${dx}px,${dy}px) scale(${before.width/rect.width})`}, {transform:'none'}],
        {duration:360, easing:'cubic-bezier(.22,.74,.18,1)'});
      continue;
    }
    const edge = side(rect);
    seat.animate(manga ? [
      {opacity:0, transform:`translate(${edge*45}%, 7%) rotate(${edge*9}deg) scale(.66)`},
      {opacity:1, transform:`translateX(${-edge*2}%) rotate(${-edge*2}deg) scale(1.055)`, offset:.68},
      {opacity:1, transform:'none'}
    ] : [
      {opacity:0, transform:`translateX(${edge*13}%) scale(.94)`},
      {opacity:1, transform:'none'}
    ], {duration:manga ? 330 : 385, easing:'cubic-bezier(.2,.68,.22,1)'});
    if (manga) {
      const lines = document.createElement('span');
      lines.className = 'speed-lines';
      lines.setAttribute('aria-hidden', 'true');
      box(seat).append(lines);
      const flash = lines.animate([{opacity:0}, {opacity:.88, offset:.45}, {opacity:0, transform:'scale(1.4)'}], 360);
      flash.onfinish = flash.oncancel = () => lines.remove();
    }
  }
}
