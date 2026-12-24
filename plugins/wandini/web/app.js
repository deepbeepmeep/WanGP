// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,icon,layer,modal,notify,api,upload,download} from './ui.js'
import * as canvas from './canvas.js'
import {objectTools,meshExport} from './objects.js'
import {sample} from './sample.js'
import {inspector,panel} from './inspector.js'
import {toolbox,showTool,previewPlacement,checkJobs,toolState,resetJobs,updateProgress,cancelTask} from './tools.js'
import {projectTabs} from './projects.js'
import {openSettings,applyTerminology} from './templates.js'
import {instructionBook} from './instructions.js'

const s={
  doc:null,id:null,revision:0,versions:[],selected:null,tool:'move',brush:36,pinRadius:100,points:[],
  current:()=>s.doc?.layers.find(l=>l.id===s.selected),
  previous:()=>history[cursor-1]?.doc,choose,commit,save,setTool,editText,replace,add,showGallery,open,
  dirty:(ignorePreview=false)=>dirty||saving||canvas.busy(ignorePreview)
}
let history=[],cursor=0,dirty=false,saving,conflict=false,timeout,stream,serial=0
let generation=0,importing
const snapshot=()=>({doc:structuredClone(s.doc),selected:s.selected})
const draftKey=id=>'wangp.wandini.'+id
const projects=s.projects=projectTabs(s,home)
const loadInstruction=instructionBook(s)

function display(){
  if(document.activeElement!==$('title')) $('title').value=s.doc.title
  const tab=projects.tabs.get(s.id)
  if(tab&&tab.title!==s.doc.title){
    tab.title=s.doc.title
    const button=$('tabs').querySelector('.docTab.active button')
    if(button) button.title=button.querySelector('span').textContent=tab.title||'Untitled'
  }
  $('undo').disabled=!cursor
  $('redo').disabled=cursor>=history.length-1
  $('compare').disabled=!s.preview&&!cursor
  $('saved').textContent=conflict?'Save copy':saving?'Saving…':dirty?'Save':'Saved'
  $('saved').classList.toggle('warn',conflict)
  canvas.redraw()
}
function choose(id){
  s.objects.clear()
  if(s.selected!==id){
    s.points=[]
    s.selected=id
    if(s.tool!=='move') showTool()
  }
  panel()
  canvas.redraw()
}
function setTool(tool,keepView=tool==='brush'||s.tool==='brush'){
  canvas.setPan(false)
  $('pointer').hidden=true
  s.objects.clear()
  s.preview=null
  s.tool=tool
  s.points=[]
  $('side').classList.remove('open')
  showTool()
  display()
  canvas.fit(keepView)
}
function editText(){
  if(!$('words')) return
  $('side').classList.add('open')
  $('words').focus()
  $('words').select()
}
function remember(){
  serial++
  dirty=true
  try{sessionStorage.setItem(draftKey(s.id),JSON.stringify({revision:s.revision,doc:s.doc}))}catch{}
  clearTimeout(timeout)
  timeout=setTimeout(autosave,520)
  display()
}
function autosave(){
  if(canvas.busy()) timeout=setTimeout(autosave,400)
  else save().catch(e=>notify(e.message))
}
function commit(refresh=true){
  if(!s.doc||s.preview) return
  if(JSON.stringify(s.doc)===JSON.stringify(history[cursor]?.doc)) return
  history.splice(cursor+1)
  history.push(snapshot())
  if(history.length>80) history.shift()
  cursor=history.length-1
  remember()
  if(refresh) panel()
  if(['select','brush','edit'].includes(s.tool)) s.refreshMask()
  if(s.tool==='brush') cleanup()
}
async function go(delta){
  await canvas.flushMask()
  const index=cursor+delta
  if(!history[index]||canvas.busy()||s.preview) return
  s.objects.clear()
  const next=structuredClone(history[index])
  const ticket=serial
  await canvas.prepare(next.doc)
  if(ticket!==serial) return
  const resize=s.doc.width!==next.doc.width||s.doc.height!==next.doc.height
  cursor=index
  Object.assign(s,next)
  s.points=[]
  panel()
  remember()
  if(resize) canvas.fit()
  if(s.tool!=='move') showTool()
  cleanup()
}
function cleanup(){
  const layers=history.slice(Math.max(0,cursor-1),cursor+1).flatMap(h=>h.doc.layers)
  canvas.prune({layers:[...layers,...s.doc.layers]})
}
async function replace(doc,id){
  if(doc.layers.length>160) throw Error('A project can contain up to 160 layers.')
  const ticket=serial
  await canvas.prepare(doc)
  if(serial!==ticket) throw Error('Canvas changed. Try this edit again.')
  const resize=s.doc.width!==doc.width||s.doc.height!==doc.height
  s.doc=doc
  // Keep the loaded pixels of a selected cutout that just joined the stack.
  s.objects.clear()
  s.selected=id||doc.layers.at(-1)?.id
  s.points=[]
  s.preview=null
  commit()
  if(resize) canvas.fit()
  cleanup()
}
async function add(l){
  const doc=structuredClone(s.doc)
  doc.layers.push(l)
  await replace(doc,l.id)
  $('layers').scrollTop=0
}
async function save(version=''){
  if(!s.doc) return
  await canvas.flushMask()
  if(canvas.busy()) throw Error('Finish this move first.')
  clearTimeout(timeout)
  if(saving){await saving;return save(version)}
  if(conflict) throw Error('A newer revision exists. Save a copy or reload from Versions.')
  if(!dirty&&!version) return
  const ticket=serial
  const data={project:s.id,revision:s.revision,doc:s.doc,version}
  saving=api('projects',data)
  display()
  try{
    const record=await saving
    s.revision=record.revision
    s.versions=record.versions
    if(ticket===serial){
      dirty=false
      sessionStorage.removeItem(draftKey(s.id))
    }
  }catch(e){
    if(e.status===409) conflict=true
    throw e
  }finally{saving=null;display()}
}
async function refresh(id){
  if(id!==s.id) return
  const stamp=++generation
  const [record,jobs]=await Promise.all([api('projects/'+id),api('projects/'+id+'/jobs')])
  if(stamp!==generation||id!==s.id) return
  checkJobs(jobs)
  if(record.revision<=s.revision||saving) return
  if(dirty||canvas.busy()||s.preview||s.orbit||document.activeElement?.matches('#title,#props input,#props textarea')){
    conflict=true
    display()
    notify('Newer version in another tab. Open Versions to save your copy.')
    return
  }
  await canvas.prepare(record.doc)
  if(stamp!==generation||id!==s.id||s.dirty()) return
  s.revision=record.revision
  s.versions=record.versions
  s.doc=record.doc
  projects.register(record)
  projects.render()
  history=[snapshot()]
  cursor=0
  choose(s.current()?.id||s.doc.layers.at(-1)?.id)
  display()
  cleanup()
}
function park(){
  const tab=projects.tabs.get(s.id)
  if(tab&&!dirty){
    tab.session={history,cursor,selected:s.selected,revision:s.revision,view:canvas.saveView(),tools:toolState()}
  }
  s.objects.clear()
  stream?.close()
  clearTimeout(timeout)
  generation++
  serial++
}
async function open(record,restore=false){
  if(s.id&&s.id!==record.id&&!conflict&&(dirty||saving)) await save()
  let draft
  if(restore) try{draft=JSON.parse(sessionStorage.getItem(draftKey(record.id)))}catch{}
  const doc=draft?.doc||record.doc
  const previous=projects.tabs.get(record.id)?.session
  const session=restore&&!draft&&previous?.revision===record.revision?previous:null
  const ticket=serial
  await canvas.prepare(doc)
  if(ticket!==serial) throw Error('Image changed while opening. Try again.')
  park()
  resetJobs(session?.tools)
  Object.assign(s,{doc,id:record.id,revision:record.revision,versions:record.versions,selected:session?session.selected:doc.layers.at(-1)?.id,preview:null})
  $('findName').value=''
  cursor=session?.cursor||0
  history=session?.history||[snapshot()]
  dirty=!!draft
  conflict=dirty&&draft.revision!==record.revision
  if(dirty) notify(conflict?'Recovered a draft. Save a copy in Versions.':'Recovered unsaved changes.')
  $('welcome').hidden=true
  for(const id of ['project','actions','editor']) $(id).hidden=false
  projects.register(record)
  projects.render()
  $('modal').close()
  panel()
  setTool('move',false)
  s.objects.pointer(true)
  cleanup()
  if(session){
    await session.tools.resume()
    session.view()
  }
  loadInstruction()
  stream=new EventSource('api/projects/'+s.id+'/events')
  stream.addEventListener('preferences',e=>{
    if(s.id===record.id) s.objects.setRepairDefault(JSON.parse(e.data).repair)
  })
  stream.addEventListener('deleted',()=>{
    if(s.id!==record.id) return
    stream.close()
    if(projects.deleting(s.id)) return
    if(s.dirty()||s.preview||s.orbit){
      conflict=true
      display()
      notify('This image was deleted elsewhere. Save a copy to keep your changes.')
    }else projects.close(s.id,true)
  })
  stream.onmessage=()=>refresh(record.id).catch(e=>notify(e.message))
  stream.addEventListener('progress',e=>updateProgress(JSON.parse(e.data)))
  location.hash=record.id
}
async function create(doc){
  if(s.doc) await save()
  await open(await api('projects',{doc}))
}
async function home(){
  if(s.doc) await save()
  park()
  resetJobs()
  history=[]
  canvas.prune({layers:[]})
  s.doc=s.id=s.preview=s.selected=null
  dirty=conflict=false
  projects.render()
  location.hash=''
  $('welcome').hidden=false
  for(const id of ['project','actions','editor']) $(id).hidden=true
  await projects.recent()
}
function versions(){
  modal('Versions','<button class="record" id="taskHistory">'+icon('history')+'Task history</button><div class="row"><input id="version" class="grow" placeholder="Version name" maxlength="80"><button id="snapshot" class="primary">Save version</button></div>'+
    '<div class="row"><button id="fork" class="box">Save a copy</button><button id="reload">Reload latest</button></div><p>Restore a version as an undoable edit. A copy starts a new project.</p>'+
    [...s.versions].reverse().map(v=>'<button class="record" data-version="'+v.id+'"><span>'+esc(v.name)+'</span><small>'+new Date(v.updated).toLocaleString()+'</small></button>').join(''))
  $('taskHistory').onclick=()=>{$('modal').close();setTool('history')}
  $('snapshot').onclick=async()=>{
    await save($('version').value||'Version '+(s.versions.length+1))
    $('modal').close()
    notify('Version saved')
  }
  $('fork').onclick=async()=>{
    if(saving) await saving.catch(()=>{})
    const record=await api('projects',{doc:{...s.doc,title:(s.doc.title+' copy').slice(0,100)}})
    sessionStorage.removeItem(draftKey(s.id))
    await open(record)
  }
  $('reload').onclick=async()=>{
    if(dirty&&!confirm('Discard this unsaved draft and load the latest version?')) return
    const record=await api('projects/'+s.id)
    sessionStorage.removeItem(draftKey(s.id))
    await open(record)
  }
  for(const button of $('modal').querySelectorAll('[data-version]')) button.onclick=async()=>{
    await replace(await api('projects/'+s.id+'/versions/'+button.dataset.version))
    $('modal').close()
  }
}
function dimensions(existing=false){
  modal(existing?'Canvas size':'Blank canvas','<div class="row"><label>Width<input id="cw" type="number" min="1" max="16384" value="'+(s.doc?.width||1280)+'"></label><label>Height<input id="ch" type="number" min="1" max="16384" value="'+(s.doc?.height||960)+'"></label></div>'+
    '<div class="row wrap">'+['1024×1024','1920×1080','1080×1350','1080×1920'].map(x=>'<button class="box" data-size="'+x+'">'+x+'</button>').join('')+'</div>'+
    (existing?'<label class="row"><input type="checkbox" id="scale">Scale all layers to fit</label>':'')+'<p id="dimError"></p><button id="make" class="primary full">'+(existing?'Resize':'Create')+'</button>')
  for(const el of $('modal').querySelectorAll('[data-size]')) el.onclick=()=>{[$('cw').value,$('ch').value]=el.dataset.size.split('×')}
  $('make').onclick=async()=>{
    const width=Number($('cw').value),height=Number($('ch').value)
    if(!width||!height||!$('cw').checkValidity()||!$('ch').checkValidity()||width*height>40000000){
      $('dimError').textContent='Use up to 40 megapixels and 16,384 px per side.'
      return
    }
    if(!existing) return create({title:'Untitled',width,height,layers:[]})
    const doc=structuredClone(s.doc)
    const k=$('scale').checked?Math.min(width/doc.width,height/doc.height):1
    for(const l of doc.layers){
      l.x=width/2+(l.x-doc.width/2)*k
      l.y=height/2+(l.y-doc.height/2)*k
      l.w*=k
      l.h*=k
      if(k>1&&l.visible) canvas.resizeDetail(l)
    }
    await replace({...doc,width,height},s.selected)
    $('modal').close()
  }
}
async function importFiles(files){
  if(s.orbit) return notify('Place or cancel the 3D object first.')
  if(importing) return notify('Wait for the current import or press Esc to cancel.')
  const controller=importing=new AbortController()
  try{
    await importPictures(files,controller.signal)
  }catch(error){
    if(!controller.signal.aborted) throw error
  }finally{
    if(importing===controller) importing=null
  }
}
async function importPictures(files,signal){
  if(files.length===1&&files[0].name?.toLowerCase().endsWith('.zip')){
    await save()
    const form=new FormData()
    form.append('file',files[0])
    const record=await api('archive',form,signal)
    importing=null
    return open(record)
  }
  const pictures=[...files].filter(f=>!f.type||f.type.startsWith('image/'))
  if(!pictures.length) return
  const ticket=serial
  let doc=s.doc?structuredClone(s.doc):null
  const separate=!doc&&pictures.length>1
  let first
  for(const file of pictures){
    const {asset,width,height}=await upload(file,false,signal)
    const name=(file.name||'Picture').replace(/\.[^.]+$/,'').slice(0,100)
    doc??={title:name,width,height,layers:[]}
    const k=Math.min(1,doc.width/width,doc.height/height)
    doc.layers.push(layer('image',name,doc,{asset,w:width*k,h:height*k}))
    if(separate){
      if(ticket!==serial||signal.aborted) return
      const record=await api('projects',{doc})
      first??=record
      projects.register(record)
      doc=null
    }
  }
  if(ticket!==serial) throw Error('Project changed during import. Drop the files again.')
  importing=null
  if(separate) return open(first)
  if(!s.doc) return create(doc)
  if(pictures.length===1) return previewPlacement(doc,doc.layers.at(-1).id,'Place image')
  await replace(doc)
  setTool('move')
}
async function showGallery(){
  const items=await api('gallery')
  if(!items.length) return notify('No pictures in the current WanGP gallery.')
  modal('WanGP gallery','<div class="grid">'+items.map((item,i)=>'<button data-index="'+i+'" title="'+esc(item.name)+'"><img loading="lazy" src="api/gallery/'+encodeURIComponent(item.id)+'"></button>').join('')+'</div>')
  for(const el of $('modal').querySelectorAll('[data-index]')) el.onclick=async()=>{
    const r=await fetch(el.querySelector('img').src)
    if(!r.ok) throw Error('Picture no longer available.')
    const b=await r.blob()
    $('modal').close()
    await importFiles([new File([b],items[el.dataset.index].name,{type:b.type})])
  }
}
async function sendObject(asMesh){
  const orbit=s.orbit,source=s.pick?.subject||s.current()
  if(!source?.asset) return
  const mesh=orbit?.mesh||source.pose?.mesh,name=source.name
  $('modal').close()
  $('objectGallery').disabled=$('poseGallery').disabled=true
  if(orbit) $('posePane').inert=$('poseBar').inert=true
  try{
    if(asMesh){
      const saved=await api('gallery/mesh/'+mesh,meshExport(source,orbit||source.pose))
      notify('Model sent to the WanGP 3D gallery · '+saved.name)
    }else{
      const picture=await canvas.objectImage(orbit?await orbit.capture():source)
      const saved=await api('gallery/'+picture.asset,{name})
      notify('Object sent to the WanGP image gallery · '+saved.name)
    }
  }finally{
    $('objectGallery').disabled=$('poseGallery').disabled=false
    if(orbit) $('posePane').inert=$('poseBar').inert=false
  }
}
function exportMenu(objectOnly=false){
  const l=s.pick?.subject||s.current(),mesh=s.orbit?.mesh||l?.pose?.mesh
  const selected=l?.visible&&l.asset
  const kind=selected&&(s.pick||l.mask||canvas.isObject(l))?'object':'layer'
  if(objectOnly&&!mesh) return sendObject(false)
  const selection=selected?'<h3>Selected '+kind+' · Send to WanGP</h3>'+
    '<button class="record" id="publishObject">'+icon('grid')+'2D image <small>PNG · Current view</small></button>'+
    (mesh?'<button class="record" id="publishMesh">'+icon('cube')+'3D model <small>GLB · Current pose and textures</small></button>':''):''
  const only=objectOnly||s.orbit
  const canvasMenu='<h3>Canvas · '+s.doc.width+' × '+s.doc.height+' px · '+s.doc.layers.filter(l=>l.visible).length+' visible layers</h3>'+
    '<button class="record" id="png">'+icon('download')+'Download PNG</button>'+
    '<button class="record" id="zip">'+icon('layers')+'Project archive <small>Sources and layer data</small></button>'+
    '<button class="record" id="publish">'+icon('grid')+'Send canvas to WanGP gallery</button>'+
    '<button class="record" id="finish">'+icon('plan')+'Upscale, SVG, 3D or video</button>'
  modal(only?'Send to gallery':'Export',selection+(only?'':canvasMenu))
  if(selected) $('publishObject').onclick=()=>sendObject(false)
  if(selected&&mesh) $('publishMesh').onclick=()=>sendObject(true)
  if(only) return
  $('finish').onclick=()=>{$('modal').close();setTool('finish')}
  $('png').onclick=async()=>{
    $('modal').close()
    const url=URL.createObjectURL(await canvas.flatten(s.doc))
    download(url,(s.doc.title||'Canvas')+'.png')
    setTimeout(()=>URL.revokeObjectURL(url),20000)
  }
  $('zip').onclick=async()=>{
    $('modal').close()
    await save()
    download('api/projects/'+s.id+'/archive',s.doc.title+'.zip')
  }
  $('publish').onclick=async()=>{
    $('modal').close()
    const picture=await upload(await canvas.flatten(s.doc))
    const saved=await api('gallery/'+picture.asset,{name:s.doc.title})
    notify('Sent to the WanGP gallery · '+saved.name)
  }
}

function shortcuts(){
  modal('Keyboard and mouse','<p>Drag a square grip on the outline to resize. Drag the curved arrow to rotate or click it for a quarter turn. Hold Shift to snap to 15° increments.</p>'+
    '<p>Drag dimmed objects outside the canvas. Click an offscreen thumbnail by the zoom controls to find an object. Bring back centers it on the canvas.</p>'+
    '<p>Scroll to zoom. Toggle Pan with H, hold Space while dragging or use the middle mouse button. Press 0 to fit.</p>'+
    '<p>O <span class="magicOnly">Wand · </span>Pick subject · V Move photo · T Text · A Select · B Repair brush · E Eraser · I Edit</p>'+
    '<p>In Repair, right-drag to erase the mask. Use [ and ] to adjust brush size.</p>'+
    '<p>Esc cancels a running task or closes the tool when idle. Use ← and → to browse generated choices.</p>'+
    '<p>Click a person or object. Shift-click to add and Alt-click to subtract. Drag to lift it. In 3D, drag to turn and Shift-drag to move.</p>'+
    '<p>Alt-click to exclude an object or erase a stroke. Alt-drag to move without snapping.</p>'+
    '<p>Use arrow keys to nudge. Hold Shift to move by ten pixels. Delete removes a layer.</p>'+
    '<p>Ctrl Z Undo · Ctrl Shift Z Redo · Ctrl D Duplicate · Ctrl S Save</p>'+
    '<p>Ctrl C copies the selected object or layer. Choose another tab and press Ctrl V to paste. You can also paste an image from the clipboard.</p>')
}
function shortcut(e){
  if($('modal').open||document.querySelector('.wgp-mv-back')||!s.doc) return
  const key=e.key.toLowerCase()
  if(canvas.busy()&&!(s.tool==='brush'&&(e.ctrlKey||e.metaKey)&&['z','y'].includes(key))) return
  if(e.target.matches('input:not(#smartPlacement,[type=range],[data-change]),textarea,select')&&!(key==='escape'&&(s.pick||s.orbit||s.picking||s.matches))) return
  if(!e.ctrlKey&&!e.metaKey&&!e.altKey){
    if(key==='h'||key==='escape'&&s.pan) return canvas.setPan(!s.pan)
    if(key==='0') return canvas.fit()
    if(s.tool==='brush'&&['[',']'].includes(key)&&$('brushSize')){
      const slider=$('brushSize')
      slider.value=s.brush+(key==='['?-1:1)*Math.max(1,Math.round(s.brush*.15))
      slider.dispatchEvent(new Event('input'))
      return
    }
  }
  if(e.target.matches('input[type=range]')&&!(e.target.id==='brushSize'&&['b','e','z','y','escape'].includes(key))) return
  if(s.objects.key(e,key,()=>shortcut(e))) return
  if(key==='escape') return setTool('move')
  if(s.preview){
    if(!s.previewPick&&s.browse&&['arrowleft','arrowright'].includes(key)){
      e.preventDefault()
      s.browse(key==='arrowleft'?-1:1)
    }
    return
  }
  if(e.ctrlKey||e.metaKey){
    const command={z:()=>go(e.shiftKey?1:-1),y:()=>go(1),d:()=>$('copy').click(),s:()=>save()}[key]
    if(command){e.preventDefault();command()}
    return
  }
  if(key==='delete'||key==='backspace') $('remove').click()
  if(key==='?') shortcuts()
  if(key==='t') $('rail').querySelector('[data-tool=text]').click()
  const tool={v:'move',a:'select',b:'brush',e:'brush',i:'edit'}[key]
  if(tool){
    s.erase=key==='e'
    if(tool==='brush'&&s.pick) return s.objects.edit(tool)
    setTool(tool)
  }
  const delta={arrowup:[0,-1],arrowdown:[0,1],arrowleft:[-1,0],arrowright:[1,0]}[key]
  if(delta&&s.tool==='pin'){
    e.preventDefault()
    return canvas.nudgePin(delta[0]*(e.shiftKey?10:1),delta[1]*(e.shiftKey?10:1))
  }
  const l=s.current()
  if(delta&&l&&!l.locked){
    e.preventDefault()
    l.x+=delta[0]*(e.shiftKey?10:1)
    l.y+=delta[1]*(e.shiftKey?10:1)
    commit()
  }
}
window.addEventListener('keydown',e=>{
  if(e.key!=='Escape'||e.isComposing||document.querySelector('.wgp-mv-back')) return
  if(!e.repeat&&importing){
    importing.abort()
    notify('Import cancelled')
  }else if(!e.repeat&&!cancelTask()&&!canvas.cancelResizes()) return
  e.preventDefault()
  e.stopImmediatePropagation()
},true)
window.addEventListener('keydown',shortcut)
window.addEventListener('paste',e=>{
  if(!e.defaultPrevented&&!$('modal').open&&!e.target.matches('textarea,input')&&e.clipboardData.files.length) importFiles(e.clipboardData.files)
})
window.addEventListener('dragover',e=>e.preventDefault())
window.addEventListener('drop',e=>{
  e.preventDefault()
  if(e.dataTransfer.files.length) importFiles(e.dataTransfer.files)
})
window.addEventListener('unhandledrejection',e=>{
  notify(e.reason?.message||String(e.reason))
  e.preventDefault()
})
window.addEventListener('beforeunload',e=>{
  if(dirty||saving||s.orbit||s.pick?.moved||s.pick?.adjusted||canvas.busy()){e.preventDefault();e.returnValue=true}
})
window.addEventListener('hashchange',async()=>{
  const requested=location.hash.slice(1)
  if(requested===(s.id||'')) return
  try{
    if(!requested) return await home()
    if(!/^[a-f0-9]{32}$/.test(requested)) throw Error('Invalid project link.')
    await save()
    await open(await api('projects/'+requested),true)
  }catch(error){
    window.history.replaceState(null,'','#'+(s.id||''))
    notify(error.message)
  }
})
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden&&s.id){refresh(s.id);canvas.redraw()}
})
const sampleProject=sample()
$('sample').onclick=async()=>{
  $('sample').disabled=true
  try{await create(await sampleProject())}finally{$('sample').disabled=false}
}
$('restore').onclick=()=>$('archive').click()
$('open').onclick=()=>$('upload').click()
$('archive').onchange=$('upload').onchange=e=>{
  const files=[...e.target.files]
  e.target.value=''
  importFiles(files)
}
$('home').onclick=$('files').onclick=home
$('export').onclick=()=>exportMenu()
$('objectGallery').onclick=$('poseGallery').onclick=()=>exportMenu(true)
$('blank').onclick=()=>dimensions()
$('gallery').onclick=showGallery
$('size').onclick=()=>dimensions(true)
$('title').onchange=()=>{
  s.doc.title=$('title').value.trim()||'Untitled'
  commit(false)
}
$('title').onkeydown=e=>{if(e.key==='Enter') e.target.blur()}
$('undo').onclick=()=>go(-1)
$('redo').onclick=()=>go(1)
$('saved').onclick=()=>conflict?versions():save()
$('versions').onclick=versions
$('review').onclick=()=>setTool('images')
$('help').onclick=shortcuts
$('preferences').onclick=()=>openSettings(s)
try{window.parent.WanGPAddonNavigation?.headerButton(window.frameElement,$('top'),'icon')}catch{}
inspector(s)
canvas.init(s)
s.objects=objectTools(s)
toolbox(s)
async function start(){
  const requested=location.hash.slice(1)
  const [active,settings]=await Promise.all([projects.restore(),api('preferences')])
  applyTerminology(settings.christmas)
  s.objects.setRepairDefault(settings.repair)
  if(/^[a-f0-9]{32}$/.test(requested)) await projects.activate(requested)
  else await projects.recent(active)
}
start().catch(e=>notify(e.message))
