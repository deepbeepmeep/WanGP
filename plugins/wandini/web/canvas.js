// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,makeCanvas,clamp,assetURL,blob,upload,uploadMask,notify,api} from './ui.js'
import {resizeMethod} from './templates.js'
import {corners,outline} from './outline.js'
import {drawMatches} from './matches.js'
import {smartEdges} from './edges.js'

const images=new Map()
const masks=new Map()
const mint='#99ffda'
const radians=degrees=>degrees*Math.PI/180
const view=$('view')
const ctx=view.getContext('2d')
const tile=makeCanvas(20,20)
const squares=tile.getContext('2d')
squares.fillStyle='#35383e'
squares.fillRect(0,0,20,20)
squares.fillStyle='#2e3036'
squares.fillRect(0,0,10,10)
squares.fillRect(10,10,10,10)
const checker=ctx.createPattern(tile,'repeat')
let state,drawPending,gesture,space,comparison,paintMask,pendingMask,maskLayer
let zoom=1,panX=0,panY=0,ox=0,oy=0,dpr=1,manualView=false

function resized(img,limit){
  const k=Math.min(1,limit/Math.max(img.width,img.height))
  if(k===1 && img instanceof HTMLCanvasElement) return img
  const c=makeCanvas(Math.max(1,Math.round(img.width*k)), Math.max(1,Math.round(img.height*k)))
  c.getContext('2d').drawImage(img,0,0,c.width,c.height)
  return c
}

async function load(key){
  if(!images.has(key)){
    const img=new Image()
    const entry={img}
    images.set(key,entry)
    img.src=assetURL(key)
    entry.ready=img.decode().then(()=>{
      entry.preview=Math.max(img.width,img.height)>1800?resized(img,1800):img
    }).catch(()=>{images.delete(key);throw Error('Could not load a picture. Reload the project to retry.')})
  }
  await images.get(key).ready
}
export async function prepare(doc){
  await Promise.all([...new Set(doc.layers.flatMap(l=>[l.asset,l.mask]).filter(Boolean))].map(load))
  await Promise.all(doc.layers.filter(l=>l.asset&&l.resize_method).map(l=>detail(l,true)))
}

// Keep source coordinates for masks, edits and undo. Only the displayed and
// exported raster changes as successive 2× versions become available.
const enhancing=new Set()
export function cancelResizes(){
  const project=state.id
  const steps=[...enhancing].filter(step=>step.project===project)
  if(!steps.length) return false
  if(gesture?.mode==='scale') gesture.stopResize=true
  for(const step of steps) step.cancelled=true
  api('projects/'+project+'/cancel-resizes',{}).then(()=>notify('Upscaling cancelled')).catch(e=>notify(e.message))
  return true
}
function updateResizeStatus(){
  const count=[...enhancing].filter(step=>step.project===state.id).length
  $('resizing').hidden=!count
  $('resizing').textContent=count>1?'Upsampling '+count+' layers…':'Upsampling 2×…'
}
function level(l,entry){
  if(!l.resize_method||!entry?.levels) return entry
  for(const image of entry.levels.get(l.resize_method)?.images||[]){
    if(l.w<=entry.img.width+.01&&l.h<=entry.img.height+.01) break
    entry=image
  }
  return entry
}
async function detail(l,cached){
  const method=l.resize_method,source=l.asset,base=images.get(source)
  if(!base?.img||!method) return
  base.levels??=new Map()
  if(!base.levels.has(method)) base.levels.set(method,{images:[]})
  const step=base.levels.get(method)
  if(step.pending){
    if(!cached&&step.cached) await step.pending
    else return
  }
  if(step.pending||l.resize_method!==method||l.asset!==source) return
  const current=step.images.at(-1)||base
  const {width,height}=current.img
  if(l.w<=width+.01&&l.h<=height+.01||width*height>10000000||Math.max(width,height)>8192) return
  step.project=state.id
  step.cached=cached
  step.cancelled=false
  if(!cached){
    enhancing.add(step)
    updateResizeStatus()
  }
  step.pending=(async()=>{
    const pic=await api('resize',{project:step.project,asset:current.asset||source,method,cached})
    if(!pic||step.cancelled) return false
    const img=new Image()
    img.src=assetURL(pic.asset)
    await img.decode()
    if(step.cancelled) return false
    step.images.push({img,asset:pic.asset,preview:Math.max(img.width,img.height)>2400?resized(img,2400):img})
    redraw()
    return true
  })()
  let added
  try{added=await step.pending}
  finally{
    step.pending=null
    enhancing.delete(step)
    updateResizeStatus()
  }
  if(added&&images.get(source)===base){
    const layers=cached?[l]:[...(state.doc?.layers||[]),state.pick?.subject,state.placing]
    const {width,height}=step.images.at(-1).img
    const next=layers.find(item=>item?.asset===source&&item.resize_method===method&&(item.w>width+.01||item.h>height+.01))
    if(next) await detail(next,cached)
  }
}
export function resizeDetail(l){
  if(!l.asset||!images.get(l.asset)?.img) return
  const method=resizeMethod()
  if(method==='off'){l.resize_method='';return}
  const {width,height}=images.get(l.asset).img
  if(l.w<=width+.01&&l.h<=height+.01) return
  l.resize_method=method
  detail(l,false).catch(e=>notify(e.message))
}
export function prune(doc){
  const keep=new Set(doc.layers.flatMap(l=>[l.asset,l.mask]))
  for(const key of images.keys()) if(!keep.has(key)) images.delete(key)
  for(const key of masks.keys()) if(!keep.has(key)) masks.delete(key)
}
function local(l,p){
  const a=radians(-l.rotation), dx=p.x-l.x,dy=p.y-l.y
  return {x:(dx*Math.cos(a)-dy*Math.sin(a))*(l.flipX?-1:1),y:(dy*Math.cos(a)+dx*Math.sin(a))*(l.flipY?-1:1)}
}
function transform(c,l){
  c.translate(l.x,l.y)
  c.rotate(radians(l.rotation))
  c.scale(l.flipX?-1:1,l.flipY?-1:1)
}
function sampleAlpha(entry){
  if(!entry.alpha){
    const c=resized(entry.preview,384)
    entry.alpha=c.getContext('2d').getImageData(0,0,c.width,c.height)
    const {width:w,height:h,data}=entry.alpha
    // Transparent padding must not count as a visible part of an offscreen object.
    let left=w,right=0,top=h,bottom=0,empty=0
    for(let y=0;y<h;y++) for(let x=0;x<w;x++){
      if(data[4*(y*w+x)+3]<=12){empty++;continue}
      left=Math.min(left,x)
      right=Math.max(right,x+1)
      top=Math.min(top,y)
      bottom=Math.max(bottom,y+1)
    }
    entry.transparent=empty>w*h*.02||[0,w-1,w*(h-1),w*h-1].filter(i=>data[i*4+3]<=12).length>=3
    if(right>left&&bottom>top) entry.frame={x:(right+left)/w/2-.5,y:(bottom+top)/h/2-.5,w:(right-left)/w,h:(bottom-top)/h}
  }
  return entry.alpha
}
export function isObject(l){
  if(!l?.asset) return false
  if(l.isolated||l.pose) return true
  const entry=images.get(l.asset)
  if(!entry?.preview) return false
  sampleAlpha(entry)
  return entry.transparent
}
function hit(l,p){
  if(!l.visible||l.locked||!l.opacity) return false
  const q=local(l,p),u=q.x/l.w+.5,v=q.y/l.h+.5
  if(u<0||u>=1||v<0||v>=1) return false
  if(!l.asset) return true
  const entry=images.get(l.asset)
  if(!entry?.preview) return false
  const {width,height,data}=sampleAlpha(entry)
  return data[4*(Math.floor(u*width)+width*Math.floor(v*height))+3]>12
}
function drawLayer(c,l,full,fade=1){
  if(!l.visible||!l.opacity) return
  const {w,h}=l
  c.save()
  transform(c,l)
  c.globalAlpha=l.opacity*fade
  c.globalCompositeOperation=l.blend
  if(l.shadow){
    const s=l.shadow*Math.hypot(c.getTransform().a,c.getTransform().b)
    c.shadowColor='#081018aa'
    c.shadowBlur=s
    c.shadowOffsetY=s*.55
  }
  if(l.brightness!==100||l.contrast!==100||l.saturation!==100||l.warmth){
    c.filter='brightness('+l.brightness+'%) contrast('+l.contrast+'%) saturate('+l.saturation+'%) sepia('+Math.abs(l.warmth)*.6+'%) hue-rotate('+(l.warmth<0?175:0)+'deg)'
  }
  c.fillStyle=l.color
  if(l.kind==='text'){
    const lines=l.text.split('\n'),spacing=h/lines.length
    c.font=(l.bold?'bold ':'')+(spacing*.95)+'px "'+l.font+'"'
    c.textAlign=l.align
    c.textBaseline='middle'
    const x=l.align==='center'?0:l.align==='left'?-w/2:w/2
    lines.forEach((s,i)=>c.fillText(s,x,spacing*(i+.54)-h/2,w))
  }else if(l.kind==='solid'){
    c.fillRect(-w/2,-h/2,w,h)
  }else if(!full&&l===state.orbit?.layer){
    c.drawImage(state.orbit.canvas,-w/2,-h/2,w,h)
  }else{
    const img=level(l,images.get(l.asset))
    if(img?.preview){
      const source=full?img.img:img.preview
      if(l.smart_edges){
        const dx=w/source.width,dy=h/source.height
        c.drawImage(smartEdges(source),-w/2-dx,-h/2-dy,w+2*dx,h+2*dy)
      }else c.drawImage(source,-w/2,-h/2,w,h)
    }
  }
  c.restore()
}
export async function flatten(doc,limit=Infinity,highlight=null){
  await prepare(doc)
  const ratio=Math.min(1,limit/Math.max(doc.width,doc.height))
  const c=makeCanvas(Math.max(1,Math.round(doc.width*ratio)),Math.max(1,Math.round(doc.height*ratio)))
  const g=c.getContext('2d')
  g.scale(c.width/doc.width,c.height/doc.height)
  for(const l of doc.layers) drawLayer(g,l,true)
  if(highlight?.mask){
    transform(g,highlight)
    g.globalAlpha=.48
    g.drawImage(maskAlpha(highlight.mask),-highlight.w/2,-highlight.h/2,highlight.w,highlight.h)
  }
  return blob(c)
}
// Render the whole object independently of the canvas crop, zoom and surrounding layers.
export async function objectImage(source){
  let l={...source}
  if(!l.opacity) throw Error('Increase the object opacity before exporting.')
  if(l.mask){
    const pic=await api('pick',{asset:l.asset,mask:l.mask})
    l=positionFragment({...l,asset:pic.asset,mask:null,resize_method:''},pic)
  }
  await prepare({layers:[l]})
  const entry=level(l,images.get(l.asset)),img=entry.img
  const {w,h}=l,angle=radians(l.rotation),c=Math.abs(Math.cos(angle)),s=Math.abs(Math.sin(angle))
  const paddedW=l.smart_edges?w+2*w/img.width:w,paddedH=l.smart_edges?h+2*h/img.height:h
  const width=paddedW*c+paddedH*s+6*l.shadow,height=paddedW*s+paddedH*c+6*l.shadow
  // Keep fine detail even when the object has been shrunk to fit a composition.
  const scale=Math.min(Math.max(1,img.width/w,img.height/h),16384/Math.max(width,height),Math.sqrt(40e6/(width*height)))
  const out=makeCanvas(Math.max(1,Math.floor(width*scale+1e-6)),Math.max(1,Math.floor(height*scale+1e-6)))
  const g=out.getContext('2d')
  g.translate(out.width/2,out.height/2)
  g.scale(out.width/width,out.height/height)
  drawLayer(g,{...l,x:0,y:0,visible:true,blend:'source-over'},true)
  return upload(await blob(out),true)
}
function maskAlpha(key){
  if(!masks.has(key)){
    const img=images.get(key).img
    const c=resized(img,Infinity), g=c.getContext('2d')
    const data=g.getImageData(0,0,c.width,c.height)
    for(let i=0;i<data.data.length;i+=4){
      data.data[i+3]=data.data[i]
      data.data[i]=69
      data.data[i+1]=255
      data.data[i+2]=190
    }
    g.putImageData(data,0,0)
    masks.set(key,c)
  }
  return masks.get(key)
}
export async function cutout(layer){
  const img=images.get(layer.asset).img,c=resized(img,Infinity)
  const g=c.getContext('2d')
  g.globalCompositeOperation='destination-in'
  g.drawImage(maskAlpha(layer.mask),0,0,c.width,c.height)
  return upload(await blob(c),true)
}
// A transparent hole is a temporary drag preview only. It never enters the document.
export function previewHole(source,mask,key){
  const c=resized(images.get(source.asset).img,1400)
  const g=c.getContext('2d')
  g.globalCompositeOperation='destination-out'
  g.drawImage(maskAlpha(mask),0,0,c.width,c.height)
  images.set(key,{preview:c,img:c})
}
export function discardPreview(key){
  images.delete(key)
  masks.delete(key)
}
export function positionFragment(l,pic){
  if(!pic.frame) return l
  const [w,h,left,top]=pic.frame
  const dx=((left+pic.width/2)/w-.5)*l.w*(l.flipX?-1:1)
  const dy=((top+pic.height/2)/h-.5)*l.h*(l.flipY?-1:1)
  const a=radians(l.rotation)
  l.x+=dx*Math.cos(a)-dy*Math.sin(a)
  l.y+=dx*Math.sin(a)+dy*Math.cos(a)
  l.w*=pic.width/w
  l.h*=pic.height/h
  return l
}
function paintStroke(l,p,start,remove){
  const img=images.get(l.asset).img
  if(start&&!paintMask){
    paintMask=makeCanvas(img.width,img.height)
    if(l.mask) paintMask.getContext('2d').drawImage(maskAlpha(l.mask),0,0,img.width,img.height)
  }
  const c=paintMask.getContext('2d'), q=local(l,p)
  const x=q.x+l.w/2,y=q.y+l.h/2
  // Draw in layer units so the on-screen brush stays round on stretched layers.
  c.save()
  c.scale(img.width/l.w,img.height/l.h)
  c.globalCompositeOperation=remove?'destination-out':'source-over'
  c.strokeStyle='#45ffbe'
  c.lineWidth=state.brush
  c.lineCap='round'
  c.beginPath()
  c.moveTo(...(gesture.prev||[x,y]))
  c.lineTo(x+.001,y)
  c.stroke()
  c.restore()
  gesture.prev=[x,y]
}
export function setPinRadius(radius){
  const slider=$('radius')
  if(!slider) return
  slider.value=Math.round(radius)
  state.pinRadius=slider.valueAsNumber
  $('radiusValue').value=state.pinRadius+' px'
  redraw()
}
function pinCenter(){
  const [u,v]=state.points[0]
  return {x:u*state.doc.width,y:v*state.doc.height}
}
function pinHit(p,touch){
  if(!state.points.length) return 'draw'
  const {x,y}=pinCenter(),d=Math.hypot(p.x-x,p.y-y)*zoom,r=state.pinRadius*zoom
  // Keep the center reachable even when zoomed far out.
  if(d>Math.min(7,r*.55)&&Math.abs(d-r)<(touch?18:10)) return 'resize'
  return d<r?'move':'draw'
}
export function nudgePin(dx,dy){
  if(!state.points.length) return
  const {x,y}=pinCenter()
  pinPosition({x:x+dx,y:y+dy})
}
function pinPosition({x,y}){
  state.points=[[clamp(x/state.doc.width,0,1),clamp(y/state.doc.height,0,1),1]]
  redraw()
}
function startPin(p,e){
  const action=pinHit(p,e.pointerType==='touch')
  if(action==='draw'){
    if(p.x<0||p.y<0||p.x>state.doc.width||p.y>state.doc.height) return notify('Choose a spot inside the canvas.')
    pinPosition(p)
  }
  const center=pinCenter()
  gesture={mode:'pin',action,center,start:p,radius:state.pinRadius,distance:Math.hypot(p.x-center.x,p.y-center.y)}
}
function dragPin(p){
  if(state.tool!=='pin') return
  const {action,center,start,radius,distance}=gesture
  const dx=p.x-start.x,dy=p.y-start.y
  if(!gesture.changed&&Math.hypot(dx,dy)*zoom<3) return
  gesture.changed=true
  if(action==='move') pinPosition({x:center.x+dx,y:center.y+dy})
  else if(action==='draw') setPinRadius(Math.hypot(dx,dy))
  else setPinRadius(radius+Math.hypot(p.x-center.x,p.y-center.y)-distance)
}
function drawPin(){
  const {x,y}=pinCenter(),r=state.pinRadius*zoom
  ctx.save()
  ctx.translate(ox+x*zoom,oy+y*zoom)
  ctx.beginPath()
  ctx.arc(0,0,r,0,Math.PI*2)
  ctx.strokeStyle='#092a28cd'
  ctx.lineWidth=3
  ctx.stroke()
  ctx.setLineDash([6,4])
  ctx.strokeStyle=mint
  ctx.lineWidth=2
  ctx.stroke()
  ctx.setLineDash([])
  ctx.strokeStyle='#092a28'
  ctx.fillStyle=mint
  const dots=r>12?[[0,0],[r,0],[-r,0],[0,r],[0,-r]]:[[0,0]]
  for(const [a,b] of dots){
    ctx.beginPath()
    ctx.arc(a,b,Math.min(5,r*.45),0,Math.PI*2)
    ctx.fill()
    ctx.stroke()
  }
  ctx.restore()
  $('hint').textContent=state.pinRadius+' px radius · Drag edge to resize · Drag inside to move'
}
export async function pinMask({width,height},point,radius){
  const c=makeCanvas(width,height),g=c.getContext('2d')
  g.fillStyle='black'
  g.fillRect(0,0,width,height)
  g.fillStyle='white'
  g.beginPath()
  g.arc(point[0]*width,point[1]*height,radius,0,Math.PI*2)
  g.fill()
  return (await upload(await blob(c))).asset
}
async function commitStroke(){
  const {asset}=await uploadMask(await blob(paintMask))
  if(asset) await load(asset)
  return asset
}
function silhouette(l){
  const image=level(l,images.get(l.asset))?.preview
  return image&&isObject(l)?outline(image):null
}
function grips(l){
  return silhouette(l)?.grips||corners
}
function selection(l){
  const z=1/zoom
  ctx.save()
  transform(ctx,l)
  const mask=(l===maskLayer&&paintMask)||(l.mask&&images.get(l.mask)?.preview&&maskAlpha(l.mask))
  const showMask=mask&&(state.preview||['brush','select','edit'].includes(state.tool))
  if(showMask){
    ctx.save()
    ctx.setTransform(dpr,0,0,dpr,0,0)
    ctx.beginPath()
    ctx.rect(ox,oy,state.doc.width*zoom,state.doc.height*zoom)
    ctx.clip()
    ctx.translate(ox,oy)
    ctx.scale(zoom,zoom)
    transform(ctx,l)
    ctx.globalAlpha=.4
    ctx.drawImage(mask,-l.w/2,-l.h/2,l.w,l.h)
    ctx.restore()
  }
  // Live brush masks are mutable. Only trace a saved mask or a cutout.
  const shape=showMask&&!paintMask?outline(mask):silhouette(l)
  const border=new Path2D()
  if(shape){
    border.addPath(shape.path,new DOMMatrix().scale(l.w,l.h))
    ctx.lineCap='round'
    ctx.lineWidth=z*3.5
    ctx.strokeStyle='#092a28cd'
    ctx.stroke(border)
  }else if(!showMask) border.rect(-l.w/2,-l.h/2,l.w,l.h)
  ctx.lineWidth=z*(shape?1.8:1.35)
  ctx.strokeStyle=l.locked?'#c3cad4':mint
  ctx.stroke(border)
  if((state.tool==='move'||state.placing)&&!l.locked){
    ctx.fillStyle='#162929'
    for(const [x,y] of grips(l)){
      ctx.fillRect(x*l.w-4*z,y*l.h-4*z,8*z,8*z)
      ctx.strokeRect(x*l.w-4*z,y*l.h-4*z,8*z,8*z)
    }
  }
  if(state.tool==='select'){
    for(const [u,v,label] of state.points){
      const x=(u-.5)*l.w,y=(v-.5)*l.h
      ctx.fillStyle=label?mint:'#fc937e'
      ctx.beginPath()
      ctx.arc(x,y,6*z,0,Math.PI*2)
      ctx.fill()
    }
  }
  ctx.restore()
}

function rotationButton(l,w,h){
  const button=$('rotateHandle')
  button.hidden=!l||l.locked||(state.tool!=='move'&&!state.placing)||!!state.pick?.erasing||!!state.picking&&!state.pick?.moving
  if(button.hidden) return
  const a=radians(l.rotation),c=Math.cos(a),s=Math.sin(a)
  const points=grips(l).map(([u,v],i)=>{
    const dx=(u*l.w*zoom+corners[i][0]*42)*(l.flipX?-1:1)
    const dy=(v*l.h*zoom+corners[i][1]*42)*(l.flipY?-1:1)
    return [ox+l.x*zoom+dx*c-dy*s,oy+l.y*zoom+dx*s+dy*c]
  })
  const bar=state.placing?$('previewBar'):$('pickMode')
  const edge=bar.hidden?18:bar.offsetTop+bar.offsetHeight+18
  const [x,y]=points.sort(([x,y],[a,b])=>(y-x)-(b-a)).find(([x,y])=>x>=18&&x<=w-18&&y>=edge&&y<h-64)||points[0]
  button.style.left=clamp(x,18,w-18)+'px'
  button.style.top=clamp(y,edge,h-64)+'px'
  button.title=Math.round(l.rotation)+'° · Drag to rotate · Click for 90° · Shift snaps to 15°'
}

export function bounds(l){
  const entry=images.get(l.asset)
  if(entry?.preview) sampleAlpha(entry)
  const f=l!==state.orbit?.layer&&entry?.frame
  const a=radians(l.rotation),c=Math.cos(a),s=Math.sin(a)
  const u=f?f.x*l.w*(l.flipX?-1:1):0,v=f?f.y*l.h*(l.flipY?-1:1):0
  const x=l.x+u*c-v*s,y=l.y+u*s+v*c
  const w=f?l.w*f.w:l.w,h=f?l.h*f.h:l.h
  const dx=(w*Math.abs(c)+h*Math.abs(s))/2,dy=(w*Math.abs(s)+h*Math.abs(c))/2
  return {x,y,left:x-dx,right:x+dx,top:y-dy,bottom:y+dy}
}
function clipped(b,doc){
  return b.left<0||b.top<0||b.right>doc.width||b.bottom>doc.height
}
function offscreen(b){
  return ox+b.right*zoom<8||oy+b.bottom*zoom<8||ox+b.left*zoom>view.clientWidth-8||oy+b.top*zoom>view.clientHeight-8
}
// Focus is a view operation. Finding a layer must never change its placement.
export function reveal(l){
  if(!l?.visible||!isObject(l)&&l!==state.placing) return
  const b=bounds(l),w=view.clientWidth,h=view.clientHeight
  if(ox+b.left*zoom>=8&&oy+b.top*zoom>=8&&ox+b.right*zoom<=w-8&&oy+b.bottom*zoom<=h-8) return
  const doc=state.preview||state.doc
  zoom=Math.min(zoom,Math.max(1,w-80)/(b.right-b.left),Math.max(1,h-170)/(b.bottom-b.top))
  panX=(doc.width/2-b.x)*zoom
  panY=(doc.height/2-b.y)*zoom
  $('side').classList.remove('open')
  redraw()
}

function outsideCanvas(layers,doc,w,h,active){
  const tray=$('offscreen'),missing=[]
  const focus=state.placing||state.orbit?.layer||state.pick?.subject
  if(!comparison&&(state.placing||!state.preview&&state.tool==='move')){
    // The workspace extends beyond the export crop. Draw that part only in
    // the editor, with the same transforms and hit testing as the composition.
    ctx.save()
    ctx.beginPath()
    ctx.rect(0,0,w,h)
    ctx.rect(ox,oy,doc.width*zoom,doc.height*zoom)
    ctx.clip('evenodd')
    ctx.translate(ox,oy)
    ctx.scale(zoom,zoom)
    for(const l of layers){
      if(!l.visible||!l.opacity||!l.asset) continue
      const b=bounds(l),outside=clipped(b,doc),away=offscreen(b)
      if(!(outside||away)||(!isObject(l)&&l!==focus)) continue
      if(outside) drawLayer(ctx,l,false,.45)
      if(away&&!l.locked&&!focus) missing.push(l)
    }
    if(focus&&!state.pick?.erasing&&offscreen(bounds(focus))) missing.push(focus)
    ctx.restore()
  }
  tray.hidden=!missing.length||!!gesture
  if(!tray.hidden){
    const key=JSON.stringify(missing.map(l=>[l.id,l.name,l.asset,l===active]))
    if(tray.dataset.key!==key){
      tray.dataset.key=key
      tray.replaceChildren(...missing.map(l=>{
        const button=document.createElement('button'),img=new Image(),label=document.createElement('span')
        button.title='Find offscreen object · '+l.name
        button.classList.toggle('active',l===active)
        img.src=assetURL(l.asset)
        img.alt=''
        label.textContent=missing.length===1?'Offscreen':l.name
        button.append(img,label)
        button.dataset.layer=l.id
        return button
      }))
    }
  }
  return missing.includes(active)
}

function draw(){
  drawPending=false
  if(!state.doc || $('editor').hidden) return
  const w=view.clientWidth,h=view.clientHeight
  const doc=comparison||state.preview||state.doc
  dpr=Math.min(devicePixelRatio,2,Math.sqrt(4200000/Math.max(1,w*h)))
  if(view.width!==Math.round(w*dpr)||view.height!==Math.round(h*dpr)){
    view.width=Math.round(w*dpr)
    view.height=Math.round(h*dpr)
  }
  ox=(w-doc.width*zoom)/2+panX
  oy=(h-doc.height*zoom)/2+panY
  ctx.setTransform(dpr,0,0,dpr,0,0)
  ctx.clearRect(0,0,w,h)
  ctx.save()
  ctx.beginPath()
  ctx.rect(ox,oy,doc.width*zoom,doc.height*zoom)
  ctx.clip()
  ctx.fillStyle=checker
  ctx.fillRect(0,0,w,h)
  ctx.translate(ox,oy)
  ctx.scale(zoom,zoom)
  const direct=!comparison&&!state.preview
  const active=state.pick?.subject||state.current()
  const layers=direct&&(state.orbit||state.pick?.moved||state.pick?.adjusted)?state.objects.layers(state.pick?.erasing?null:state.orbit?.layer||active):doc.layers
  for(const l of layers) drawLayer(ctx,l,false)
  if(direct&&state.matches){
    ctx.save()
    transform(ctx,state.matches.source)
    drawMatches(ctx,state.matches,zoom)
    ctx.restore()
  }
  const pin=direct&&state.tool==='pin'&&state.points.length
  if(pin){
    const {x,y}=pinCenter()
    ctx.beginPath()
    ctx.arc(x,y,state.pinRadius,0,Math.PI*2)
    ctx.fillStyle='#99ffda26'
    ctx.fill()
  }
  if(gesture?.mode==='pick'&&!gesture.result){
    const {start,end}=gesture
    ctx.strokeStyle=mint
    ctx.lineWidth=2/zoom
    ctx.beginPath()
    ctx.arc(start.x,start.y,6/zoom,0,Math.PI*2)
    ctx.moveTo(start.x,start.y)
    ctx.lineTo(end.x,end.y)
    ctx.stroke()
  }
  ctx.restore()
  const away=outsideCanvas(layers,doc,w,h,state.placing||active)
  if(pin) drawPin()
  const selectable=direct&&!state.matches&&state.tool!=='pin'&&active?.visible&&!state.orbit&&!state.pick?.erasing&&!state.objects.photo(active)
  const transformTarget=away?null:selectable?active:comparison?null:state.placing
  if(transformTarget&&!document.querySelector('.edgeOption:hover')){
    ctx.save()
    ctx.translate(ox,oy)
    ctx.scale(zoom,zoom)
    selection(transformTarget)
    ctx.restore()
  }
  if(!comparison&&state.preview&&state.previewMask){
    const target=doc.layers.find(l=>l.id===state.previewMask)
    if(target){
      ctx.save()
      ctx.translate(ox,oy)
      ctx.scale(zoom,zoom)
      selection(target)
      ctx.restore()
    }
  }
  $('centerObject').hidden=!selectable||!!state.pick||!isObject(active)||!clipped(bounds(active),doc)
  state.objects.display(direct,active,ox,oy,zoom,gesture||away)
  rotationButton(transformTarget,w,h)
  const protectedLayer=!!(state.preview||state.matches||!state.orbit&&(state.pick||state.picking))
  for(const id of ['layers','props','lower','raise','copy','remove']) $(id).inert=protectedLayer
  $('project').inert=$('actions').inert=!!state.preview
  $('fit').textContent=Math.round(zoom*1000)/10+'%'
  $('size').disabled=!!state.preview
  $('size').textContent=doc.width+' × '+doc.height
}
export function redraw(){
  if(!drawPending) requestAnimationFrame(draw)
  drawPending=true
}
export function saveView(){
  const view={zoom,panX,panY,manualView}
  return ()=>{
    zoom=view.zoom
    manualView=view.manualView
    panX=view.panX
    panY=view.panY
    redraw()
  }
}
export function fit(keepManual=false){
  if(keepManual&&manualView) return redraw()
  manualView=false
  const d=state.preview||state.doc
  if(!d) return
  const margin=state.tool==='move'?Math.min(190,view.clientHeight*.25):112+($('previewBar').hidden?0:$('previewBar').offsetHeight)
  zoom=Math.max(.001,Math.min((view.clientWidth-64)/d.width,(view.clientHeight-margin)/d.height,3))
  panX=panY=0
  redraw()
}
function adjustZoom(factor,x=0,y=0){
  manualView=true
  const next=clamp(zoom*factor,.005,32)
  panX=x+(panX-x)*next/zoom
  panY=y+(panY-y)*next/zoom
  zoom=next
  if(state.tool==='brush') sizeBrush()
  redraw()
}
export function setPan(enabled){
  state.pan=!!enabled
  $('pan').setAttribute('aria-pressed',String(state.pan))
  view.classList.toggle('pan',enabled||!!space)
  if(enabled||space){
    $('pointer').hidden=true
    hoverMatch(null)
  }
}
const world=e=>({x:(e.offsetX-ox)/zoom,y:(e.offsetY-oy)/zoom})
function matchAt(p){
  if(!p||p.x<0||p.y<0||p.x>state.doc.width||p.y>state.doc.height) return
  const group=state.matches
  return group.hit(local(group.source,p),zoom)
}
function hoverMatch(item){
  if(state.matches&&state.matches.hover!==item){
    state.matches.hover=item
    redraw()
  }
}
function handle(l,p){
  if(!l||l.locked||!l.visible||(state.tool!=='move'&&!state.placing)||state.objects.photo(l)) return
  const {x,y}=local(l,p)
  if(grips(l).some(([u,v])=>Math.hypot(x-u*l.w,y-v*l.h)<11/zoom)) return 'scale'
}
function followPointer(g){
  if(!g.result||g.result!==state.pick) return
  const dx=g.end.x-g.start.x,dy=g.end.y-g.start.y
  g.result.moved=Math.hypot(dx,dy)*zoom>4
  g.result.subject.x=g.x+(g.result.moved?dx:0)
  g.result.subject.y=g.y+(g.result.moved?dy:0)
}
function down(e){
  if(gesture||!state.doc) return
  if(pendingMask&&(state.tool!=='brush'||state.current()!==maskLayer)) return
  document.activeElement?.blur()
  $('side').classList.remove('open')
  view.setPointerCapture(e.pointerId)
  const p=world(e)
  function pan(){
    e.preventDefault()
    view.classList.add('dragPan')
    $('pointer').hidden=true
    gesture={mode:'pan',x:e.clientX-panX,y:e.clientY-panY}
  }
  if(space||state.pan||e.button===1) return pan()
  if(state.placing&&!e.button){
    const l=state.placing,mode=handle(l,p)
    if(mode||hit(l,p)){
      gesture={mode:mode||'move',l,start:p,initial:{...l}}
      return
    }
  }
  if(state.preview&&state.previewPick&&!e.button){
    const {layer,select}=state.previewPick
    const q=local(layer,p),u=q.x/layer.w+.5,v=q.y/layer.h+.5
    if(u<0||u>1||v<0||v>1) return notify('Click inside the preview image.')
    return select([u,v,1])
  }
  if(state.preview) return pan()
  if($('poseBar').inert) return
  if(state.picking&&!state.orbit){
    if(state.pick?.moving){
      const l=state.pick.subject,mode=handle(l,p)
      if(mode||hit(l,p)) gesture={mode:mode||'move',l,start:p,initial:{...l},live:true}
    }
    return
  }
  if(state.orbit){
    const o=state.orbit
    gesture={mode:'pose',o,start:p,slide:o.slide||e.shiftKey,initial:{...o.layer},yaw:o.yaw,pitch:o.pitch}
    return
  }
  if(state.matches){
    const item=matchAt(p)
    if(item&&!e.button) state.objects.toggleMatch(item)
    return
  }
  let l=state.pick?.subject||state.current()
  if(state.tool==='pin') return startPin(p,e)
  if(['brush','select'].includes(state.tool)){
    if(!l?.asset||l.locked||!l.visible) return notify('Choose an unlocked, visible picture layer.')
    const q=local(l,p)
    if(Math.abs(q.x)>l.w/2||Math.abs(q.y)>l.h/2) return
    if(state.tool==='brush'){
      // Another stroke may start before the last PNG upload has finished.
      // Keep the live mask and publish only the most recent upload.
      pendingMask=null
      maskLayer=l
      gesture={mode:'brush',l,remove:e.altKey||e.button===2||state.erase}
      paintStroke(l,p,true,gesture.remove)
    }else{
      if(state.points.length<64) state.points.push([q.x/l.w+.5,q.y/l.h+.5,e.altKey||e.button===2?0:1])
      state.onPoints()
    }
    redraw()
    return
  }
  const mode=handle(l,p)
  const refine=!mode&&state.pick&&(e.shiftKey||e.altKey||e.button===2||state.pick.correction!=null)
  if(!mode&&(!state.pick||refine||!hit(l,p))){
    l=refine?state.pick.source:state.doc.layers.findLast(item=>hit(item,p))
    if(!l){
      state.choose(null)
      return
    }
    if(!refine) state.choose(l.id)
    if(state.objects.photo(l)){
      const q=local(l,p)
      const point=[q.x/l.w+.5,q.y/l.h+.5,e.altKey||e.button===2?0:1]
      if(refine&&state.pick.correction!=null) point[2]=state.pick.correction
      if(point.some(v=>v<0||v>1)) return
      if(!refine) point[2]=1
      gesture={mode:'pick',start:p,end:p,l,point,refine}
      redraw()
      return
    }
  }
  gesture={mode:mode||'move',l,start:p,initial:{...l}}
}
function move(e){
  const p=world(e)
  const marker=$('pointer')
  if(state.tool==='brush'&&!space&&!state.pan&&gesture?.mode!=='pan'&&state.current()?.asset){
    marker.hidden=false
    marker.classList.toggle('erase',!!(state.erase||e.altKey||gesture?.remove))
    sizeBrush()
    marker.style.transform='translate('+e.offsetX+'px,'+e.offsetY+'px) translate(-50%,-50%)'
  }else marker.hidden=true
  if(!gesture){
    if(space||state.pan) return
    if(state.matches){
      const item=!state.picking&&matchAt(p)
      hoverMatch(item)
      view.style.cursor=state.picking?'progress':item?'pointer':'default'
      return
    }
    if(state.tool==='pin'&&!state.preview){
      const action=pinHit(p,e.pointerType==='touch')
      if(action==='resize'){
        const {x,y}=pinCenter()
        const angle=Math.round(Math.atan2(p.y-y,p.x-x)*4/Math.PI)
        view.style.cursor=['ew','nwse','ns','nesw'][(angle+4)%4]+'-resize'
      }else view.style.cursor=action==='move'?'move':'crosshair'
      return
    }
    const h=handle(state.placing||state.pick?.subject||state.current(),p)
    view.style.cursor=state.orbit?(state.orbit.slide||e.shiftKey?'move':'grab'):state.picking&&!state.pick?.moving?'progress':h==='scale'?'nwse-resize':state.placing?(hit(state.placing,p)?'move':'grab'):
      state.pick&&hit(state.pick.subject,p)?'move':state.objects.photo(state.current())||['select','pin','brush'].includes(state.tool)?'crosshair':'default'
    return
  }
  const {l,initial:b,start,mode}=gesture
  if(mode==='pin') return dragPin(p)
  if(mode==='pick'){
    gesture.end=p
  }else if(mode==='pose'){
    if(gesture.o!==state.orbit) return
    if(gesture.slide){
      gesture.o.layer.x=b.x+p.x-start.x
      gesture.o.layer.y=b.y+p.y-start.y
    }else{
      gesture.o.turn(gesture.yaw+(p.x-start.x)*zoom*.6,gesture.pitch+(p.y-start.y)*zoom*.6)
    }
  }else if(mode==='pan'){
    manualView=true
    panX=e.clientX-gesture.x
    panY=e.clientY-gesture.y
  }else if(mode==='brush'){
    paintStroke(l,p,false,gesture.remove)
  }else if(Math.hypot(p.x-start.x,p.y-start.y)*zoom<2&&!gesture.changed) return
  else if(mode==='move'){
    l.x=b.x+p.x-start.x
    l.y=b.y+p.y-start.y
    if(!e.altKey){
      if(Math.abs(l.x-state.doc.width/2)*zoom<4) l.x=state.doc.width/2
      if(Math.abs(l.y-state.doc.height/2)*zoom<4) l.y=state.doc.height/2
    }
  }else if(mode==='rotate'){
    const a=b.rotation+(Math.atan2(p.y-l.y,p.x-l.x)-Math.atan2(start.y-l.y,start.x-l.x))*180/Math.PI
    l.rotation=Math.round(a/(e.shiftKey?15:1))*(e.shiftKey?15:1)
  }else if(mode==='scale'){
    const k=clamp(Math.hypot(p.x-l.x,p.y-l.y)/Math.max(.001,Math.hypot(start.x-l.x,start.y-l.y)),.01,65536/Math.max(b.w,b.h))
    l.w=b.w*k
    l.h=b.h*k
    if(!gesture.stopResize) resizeDetail(l)
  }
  if(['move','rotate','scale'].includes(mode)){
    gesture.changed=true
    if(state.pick) state.pick.moved=true
  }
  redraw()
}
async function up(){
  if(!gesture) return
  const g=gesture,{l,mode}=g
  gesture=null
  if(mode==='pin'){
    if(state.tool==='pin'&&g.action==='move'&&!g.changed) pinPosition(g.start)
    return
  }
  if(mode==='rotate'&&!g.changed){
    l.rotation+=90
    if(state.pick) state.pick.moved=true
  }
  redraw()
  if(g.live){
    g.release?.()
    return
  }
  if(mode==='pick'){
    // Finish the gesture before saving the revision used by the SAM job.
    const result=await state.objects.select(l,g.point,g.refine)
    if(result&&state.pick===result){
      Object.assign(g,{result,x:result.subject.x,y:result.subject.y})
      followPointer(g)
      if(result.moved) await state.objects.lift()
    }
    return
  }
  if(mode==='pan') view.classList.remove('dragPan')
  if(mode==='pan'||mode==='pose'||state.placing) return
  if(state.pick){
    if(state.pick.moved) await state.objects.lift()
    return
  }
  if(mode==='brush'){
    $('pointer').classList.toggle('erase',!!state.erase)
    const task=commitStroke()
    pendingMask=task
    try{
      const asset=await task
      if(pendingMask!==task) return
      if(asset) masks.set(asset,paintMask)
      l.mask=asset
    }finally{
      if(pendingMask===task){
        pendingMask=paintMask=maskLayer=null
        redraw()
      }
    }
  }
  state.commit()
}
export const busy = (ignorePreview=false)=>Boolean(pendingMask||gesture&&!(ignorePreview&&(gesture.live||gesture.mode==='pose'||gesture.mode==='pan')))
export const finishDrag = ()=>gesture?.live?new Promise(resolve=>gesture.release=resolve):undefined
export async function flushMask(){
  while(pendingMask) await pendingMask
}
export function sizeBrush(){
  const marker=$('pointer')
  marker.style.width=marker.style.height=Math.max(3,state.brush*zoom)+'px'
}
export function init(s){
  state=s
  // Give an unobstructed view of the edge when comparing the two settings.
  for(const event of ['pointerover','pointerout']) document.addEventListener(event,e=>{
    if(e.target.closest('.edgeOption')) redraw()
  })
  $('offscreen').onclick=e=>{
    const id=e.target.closest('button')?.dataset.layer
    if(!id) return
    const focus=s.placing||s.orbit?.layer||s.pick?.subject
    if(!focus) s.choose(id)
    reveal(focus||s.current())
  }
  $('centerObject').onclick=()=>{
    const l=s.current()
    if(!l||l.locked||s.pick||s.preview||s.orbit) return
    const b=bounds(l)
    l.x+=s.doc.width/2-b.x
    l.y+=s.doc.height/2-b.y
    fit()
    s.commit()
  }
  const rotate=$('rotateHandle')
  rotate.onpointerdown=e=>{
    if(gesture||e.button!==0) return
    e.preventDefault()
    view.setPointerCapture(e.pointerId)
    const rect=view.getBoundingClientRect()
    const start=world({offsetX:e.clientX-rect.left,offsetY:e.clientY-rect.top})
    const l=state.placing||state.pick?.subject||state.current()
    if(!l) return
    gesture={mode:'rotate',l,start,initial:{...l},live:!!state.pick?.moving}
  }
  rotate.onclick=e=>{
    if(e.detail||gesture) return
    const l=state.placing||state.pick?.subject||state.current()
    if(!l) return
    l.rotation+=90
    if(state.placing) redraw()
    else if(state.pick) state.objects.lift()
    else state.commit()
  }
  view.onpointerdown=down
  view.onpointermove=move
  view.onpointerleave=()=>{$('pointer').hidden=true;hoverMatch(null)}
  view.onlostpointercapture=up
  view.oncontextmenu=e=>e.preventDefault()
  view.ondblclick=()=>{
    if(state.tool==='move'&&state.current()?.kind==='text') state.editText()
  }
  view.onwheel=e=>{
    e.preventDefault()
    adjustZoom(Math.exp(clamp(-e.deltaY*.002,-.5,.5)),e.offsetX-view.clientWidth/2,e.offsetY-view.clientHeight/2)
  }
  $('pan').onclick=()=>setPan(!state.pan)
  $('fit').onclick=()=>fit()
  $('minus').onclick=()=>adjustZoom(.8)
  $('plus').onclick=()=>adjustZoom(1.25)
  $('compare').onpointerdown=e=>{
    e.currentTarget.setPointerCapture(e.pointerId)
    comparison=state.preview?state.doc:state.previous()
    if(!comparison) notify('Make an edit first.')
    redraw()
  }
  $('compare').onlostpointercapture=()=>{comparison=null;redraw()}
  window.addEventListener('keydown',e=>{
    if(e.code!=='Space'||!state.doc||$('modal').open||document.querySelector('.wgp-mv-back')||
      e.target.matches('input:not([type=range]),textarea,select,[contenteditable=true]')||
      e.target.matches('button:focus-visible')&&!view.matches(':hover')) return
    e.preventDefault()
    space=true
    setPan(state.pan)
  })
  const releaseSpace=()=>{space=false;setPan(state.pan)}
  window.addEventListener('keyup',e=>{if(e.code==='Space') releaseSpace()})
  window.addEventListener('blur',releaseSpace)
  window.addEventListener('resize',()=>fit())
}
