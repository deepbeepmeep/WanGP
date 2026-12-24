// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,icon,choices,assetURL,uid,notify,clamp} from './ui.js'
import {redraw,resizeDetail,reveal,isObject} from './canvas.js'

const blends={'source-over':'Normal',multiply:'Multiply',screen:'Screen',overlay:'Overlay','soft-light':'Soft light',darken:'Darken',lighten:'Lighten',difference:'Difference'}
const fonts=['Arial','Georgia','Verdana','Impact','Courier New','Trebuchet MS']
const align={left:'Left',center:'Center',right:'Right'}
let s,dragged
const stack=()=>s.doc.layers
const current=()=>s.current()

function setupLayerDivider(){
  const bar=$('layerDivider'),side=$('side'),list=$('stack')
  const key='wangp.wandini.stackHeight'
  let drag
  function resize(percent){
    side.style.setProperty('--stack-height',clamp(percent,0,100)+'%')
  }
  function measure(){
    if(!side.clientHeight) return
    const percent=100*list.offsetHeight/side.clientHeight
    bar.setAttribute('aria-valuenow',Math.round(percent))
    return percent
  }
  function save(){
    const percent=measure()
    if(percent==null) return
    resize(percent)
    try{localStorage.setItem(key,percent)}catch{}
  }
  function reset(){
    side.style.removeProperty('--stack-height')
    try{localStorage.removeItem(key)}catch{}
    measure()
  }
  try{
    const saved=Number(localStorage.getItem(key))
    if(saved>0&&saved<100) resize(saved)
  }catch{}
  bar.onfocus=measure
  bar.onpointerdown=e=>{
    if(e.button||drag) return
    bar.setPointerCapture(e.pointerId)
    drag={id:e.pointerId,start:e.clientY,height:list.offsetHeight,total:side.clientHeight}
  }
  bar.onpointermove=e=>{
    if(drag?.id!==e.pointerId) return
    resize(100*(drag.height+e.clientY-drag.start)/drag.total)
    drag.changed=true
  }
  bar.onlostpointercapture=e=>{
    if(drag?.id!==e.pointerId) return
    if(drag.changed) save()
    drag=null
  }
  bar.ondblclick=reset
  bar.onkeydown=e=>{
    const step=e.shiftKey?40:10
    const height={ArrowUp:list.offsetHeight-step,ArrowDown:list.offsetHeight+step,Home:0,End:side.clientHeight}[e.key]
    if(height==null&&e.key!=='Enter') return
    e.stopPropagation()
    e.preventDefault()
    if(e.key==='Enter') return reset()
    resize(100*height/side.clientHeight)
    save()
  }
}

function reorder(l,index){
  const layers=stack()
  if(!l||l.locked||index<0||index>=layers.length) return
  layers.splice(layers.indexOf(l),1)
  layers.splice(index,0,l)
  s.selected=l.id
  s.commit()
}
export function inspector(state){
  s=state
  setupLayerDivider()
  $('toggle').onclick=()=>$('side').classList.toggle('open')
  $('closeSide').onclick=()=>$('side').classList.remove('open')
  $('lower').onclick=()=>reorder(current(),stack().indexOf(current())-1)
  $('raise').onclick=()=>reorder(current(),stack().indexOf(current())+1)
  $('remove').onclick=()=>{
    if(!current()||current().locked) return
    const index=stack().indexOf(current())
    stack().splice(index,1)
    s.choose(stack()[index]?.id||stack().at(-1)?.id)
    s.commit()
  }
  $('copy').onclick=()=>{
    const l=current()
    if(!l||stack().length>=160) return
    const copy={...l,name:(l.name+' copy').slice(0,128),id:uid(),x:l.x+14,y:l.y+14,locked:false,visible:true}
    stack().push(copy)
    s.choose(copy.id)
    s.commit()
  }
}
function layerRow(l){
  const el=document.createElement('div')
  el.className='layer'+(s.selected===l.id?' active':'')
  el.draggable=!l.locked
  const thumb=l.asset?'<img loading="lazy" src="'+assetURL(l.asset)+'">':icon(l.kind)
  el.innerHTML='<button title="'+(l.visible?'Hide':'Show')+' layer">'+icon(l.visible?'eye':'hidden')+'</button>'+
    '<span class="thumb" style="color:'+l.color+'">'+thumb+'</span>'+
    '<span class="grow ellipsis '+(l.visible?'':'dim')+'" title="'+esc(l.name)+'">'+esc(l.name)+'</span>'+
    (l.pose?'<span class="type">3D</span>':'')+(l.mask?'<span title="Saved selection">'+icon('select')+'</span>':'')+
    '<button title="'+(l.locked?'Unlock':'Lock')+' layer" class="'+(l.locked?'':'dim')+'">'+icon(l.locked?'lock':'unlock')+'</button>'
  el.onclick=e=>{
    const button=e.target.closest('button')
    if(!button){
      s.choose(l.id)
      reveal(l)
      return
    }
    if(button===el.firstChild) l.visible=!l.visible
    else l.locked=!l.locked
    s.commit()
  }
  el.ondragstart=e=>{
    if(s.orbit){e.preventDefault();return notify('Place or cancel the pose before reordering layers.')}
    dragged=l
    e.dataTransfer.setData('text/plain',l.id)
  }
  el.ondragend=()=>{dragged=null;document.querySelectorAll('.drop').forEach(row=>row.classList.remove('drop'))}
  el.ondragover=e=>{if(dragged){e.preventDefault();el.classList.add('drop')}}
  el.ondragleave=()=>el.classList.remove('drop')
  el.ondrop=e=>{
    if(!dragged) return
    e.preventDefault()
    reorder(dragged,stack().indexOf(l))
    dragged=null
  }
  return el
}
export function panel(){
  $('layers').replaceChildren(...[...stack()].reverse().map(layerRow))
  const l=current()
  $('count').textContent=stack().length
  if(l&&l===stack().at(-1)) $('layers').scrollTop=0
  $('lower').disabled=!l||l.locked||stack().indexOf(l)===0
  $('raise').disabled=!l||l.locked||stack().indexOf(l)===stack().length-1
  $('remove').disabled=!l||l.locked
  $('copy').disabled=!l||stack().length===160
  const el=$('props')
  const opened=el.querySelector('details')?.open
  if(!l||l.locked){
    el.innerHTML=l?'<p>Unlock this layer to edit it.</p>':'<p>Click a layer to edit it. Add a picture, type or a color using the tools.</p>'
    return
  }
  const field=(key,label,min,max)=>'<label>'+label+'<input data-prop="'+key+'" type="number" step="any" min="'+min+'" max="'+max+'" value="'+(Math.round(l[key]*10)/10)+'"></label>'
  const range=(key,label,min=0,max=200)=>{
    const value=Math.round(key==='opacity'?l[key]*100:l[key])
    return '<label class="range">'+label+'<input data-prop="'+key+'" type="range" min="'+min+'" max="'+max+'" value="'+value+'"><output>'+value+'</output></label>'
  }
  const select=(key,values)=>'<select aria-label="'+key+'" data-prop="'+key+'">'+choices(values,l[key])+'</select>'
  const toggle=(key,name,html)=>'<button class="box '+(l[key]?'active':'')+'" title="'+name+'" data-toggle="'+key+'">'+html+'</button>'
  const text=l.kind==='text'
  el.innerHTML='<div class="row"><input data-prop="name" aria-label="Layer name" maxlength="128" value="'+esc(l.name)+'">'+
    (!l.asset?'<input type="color" aria-label="Color" data-prop="color" value="'+l.color+'">':'')+'</div>'+
    (text?'<label>Text<textarea id="words" data-prop="text" maxlength="2048">'+esc(l.text)+'</textarea></label><div class="row">'+
    select('font',Object.fromEntries(fonts.map(f=>[f,f])))+select('align',align)+toggle('bold','Bold','<b>B</b>')+'</div>':'')+
    range('opacity','Opacity',0,100)+'<div class="row">'+select('blend',blends)+toggle('flipX','Flip horizontally',icon('flipX'))+toggle('flipY','Flip vertically',icon('flipY'))+'</div>'+
    (isObject(l)?'<label class="row edgeOption" title="Reduce halos and close tiny gaps. Hover here to inspect the edge without the outline."><input type="checkbox" id="smartEdges" '+(l.smart_edges?'checked':'')+'>Smart edges</label>':'')+
    '<button class="box full" id="copyLayerTo">'+icon('copy')+'Copy to another image…</button>'+
    '<div class="row">'+field('x','Center X',-65536,65536)+field('y','Center Y',-65536,65536)+field('rotation','Angle °',-3600,3600)+'</div>'+
    '<div class="row">'+field('w','Width',.01,65536)+field('h','Height',.01,65536)+'</div>'+
    '<details '+(opened?'open':'')+'><summary>Light and color</summary>'+
    range('brightness','Brightness')+range('contrast','Contrast')+range('saturation','Saturation')+range('warmth','Warmth',-100,100)+range('shadow','Shadow',0,100)+
    '<button id="reset">Reset adjustments</button></details>'+
    (l.asset?'<div class="row wrap" style="margin-top:12px"><button class="box grow" id="quickSelect">'+icon('select')+'Select</button><button class="box grow" id="quickEdit">'+icon('edit')+'Edit</button><button class="box grow" id="quickSplit">'+icon('layers')+'Split</button></div>':'')
  $('copyLayerTo').onclick=s.projects.copyTo
  if($('smartEdges')) $('smartEdges').onchange=e=>{
    l.smart_edges=e.target.checked
    s.commit(false)
  }
  for(const input of el.querySelectorAll('[data-prop]')){
    const key=input.dataset.prop
    input.oninput=()=>{
      if(input.type==='range'||input.type==='number'){
        if(!input.value) return
        const n=clamp(Number(input.value),Number(input.min),Number(input.max))
        l[key]=key==='opacity'?n/100:n
        if(key==='w'||key==='h') resizeDetail(l)
        if(input.type==='range') input.nextSibling.textContent=n
      }else{
        if(key==='text'&&l.name===l.text.slice(0,45)){
          l.name=input.value.slice(0,45)
          el.querySelector('[data-prop=name]').value=l.name
        }
        l[key]=input.value
      }
      redraw()
    }
    input.onchange=()=>{
      if(input.type==='number') input.value=l[key]
      s.commit(false)
      if(key==='name'||key==='text') $('layers').replaceChildren(...[...stack()].reverse().map(layerRow))
    }
  }
  for(const btn of el.querySelectorAll('[data-toggle]')) btn.onclick=()=>{
    const key=btn.dataset.toggle
    l[key]=!l[key]
    s.commit()
  }
  $('reset').onclick=()=>{
    Object.assign(l,{brightness:100,contrast:100,saturation:100,warmth:0,shadow:0})
    s.commit()
  }
  if(l.asset) for(const key of ['Select','Edit','Split']) $('quick'+key).onclick=()=>s.setTool(key.toLowerCase())
}
