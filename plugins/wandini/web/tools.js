// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,icon,layer,lettering,uid,notify,api,upload,choices,assetURL} from './ui.js'
import {redraw,fit,saveView,cutout,flatten,pinMask,setPinRadius,prepare,positionFragment,isObject,flushMask,setPan,sizeBrush} from './canvas.js'
import {picker,setTemplate,preferences} from './templates.js'
import {renderDraft} from './execute.js'
import {suggestions,markApplied,remaining} from './suggestions.js'
import {instructionField,bindInstructions} from './instructions.js'
import {previewItem,preview as viewPictures,thumbnail,bindThumbnails} from './previews.js'

const tools={
  move:'Pointer',image:'Add',text:'Text',split:'Split',edit:'Edit',brush:'Repair',pin:'Place',
  generate:'Create',expand:'Expand',select:'Select',upscale:'Upscale',plan:'Deepy'
}
const tips={
  move:'Pick, move, resize or rotate objects',
  image:'Import or generate a picture, or add a solid color',
  text:'Add editable text to the canvas',
  split:'Separate a photo into movable layers',
  edit:'Describe a change to the selection or layer',
  brush:'Paint over an area to remove or replace it (B)',
  pin:'Click or drag a circle to generate an object',
  generate:'Generate a new picture from a prompt',
  expand:'Extend the scene beyond its edges',
  select:'Mark an area with clicks or a name',
  upscale:'Enlarge the whole picture with AI',
  plan:'Ask Deepy to suggest edits or run and check a draft'
}
const actions={...tools,execute:'Deepy · Execute',inpaint:'Repair',object3d:'Textured 3D',subject:'Subject',matte:'Fibo matte',erase:'Erase',lift:'Lift and repair',vector:'SVG',mesh:'3D',video:'Video',upscale:'Upscale',finish:'Finish'}
const splitters={ming:'Ming Design-Layer 0.2',layered:'Qwen Image Layered'}
const finishing={upscale:'Upscale',vector:'SVG · Unlimited',mesh:'3D with textures',video:'Video'}
const raster=['select','brush','edit','split']
const btn=(id,label,primary=false)=>'<button class="'+(primary?'primary full':'box')+'" id="'+id+'">'+label+'</button>'
const close=()=>'<button title="Close tool" id="closeTool">'+icon('close')+'</button>'
const heading=name=>'<div class="row"><h2 class="grow">'+esc(name)+'</h2>'+close()+'</div>'
const toggle=(id,label)=>'<label class="row"><input type="checkbox" id="'+id+'">'+label+'</label>'
const promptField=placeholder=>'<label><span class="magicOnly">Spell · </span>Instruction<textarea id="prompt" rows="4" maxlength="3000" placeholder="'+esc(placeholder)+'"></textarea></label>'
const model=values=>'<label>Model<select id="model">'+choices(values)+'</select></label>'
const options=()=>toggle('draft','Draft · about 0.25 MP')+'<details><summary>Seed</summary><label>Random when empty<input type="number" id="seed" placeholder="Random" min="0" max="2147483647"></label></details>'
const variations=()=>'<label class="variations" for="choices">Choices <output id="choiceCount">1</output></label>'+
  '<input type="range" min="1" max="4" step="1" value="1" id="choices">'+options()
const counts={},deepyOptions={layerInfo:true,inspect:false}
function setupDeepyOptions(){
  for(const id of Object.keys(deepyOptions)){
    const input=$(id),key='wangp.wandini.deepy.'+id
    try{
      const saved=localStorage.getItem(key)
      if(saved!==null) deepyOptions[id]=saved==='true'
    }catch{}
    input.checked=deepyOptions[id]
    input.onchange=()=>{
      deepyOptions[id]=input.checked
      try{localStorage.setItem(key,String(input.checked))}catch{}
    }
  }
}
function setupChoices(tool){
  const slider=$('choices'),key='wangp.wandini.choices.'+tool
  let count=counts[tool]
  try{count=localStorage.getItem(key)??count}catch{}
  slider.value=$('choiceCount').value=/^[1-4]$/.test(count)?count:1
  slider.oninput=()=>{
    counts[tool]=$('choiceCount').value=slider.value
    try{localStorage.setItem(key,slider.value)}catch{}
  }
}
const row=content=>'<div class="row wrap">'+content+'</div>'
let s,jobs=[],drafts={},reference,reason='',reviewing,reviewDoc,awaiting,readyId,pending,submitted,stopping,openStep
export function toolbox(state){
  s=state
  const tip=$('toolTip')
  const hideTip=()=>tip.hidden=true
  $('rail').onscroll=hideTip
  window.addEventListener('resize',hideTip)
  s.onPoints=()=>{
    if($('points')) $('points').textContent=s.points.length? s.points.length+' point'+(s.points.length>1?'s':''):'No points'
    if($('objectLimit')) $('objectLimit').hidden=!!s.points.length
  }
  s.refreshMask=()=>{
    const l=s.current()
    if(!$('selection')) return
    if(s.tool==='brush'){
      $('clear').disabled=!l?.mask
      $('run').disabled=!l?.mask
    }
    $('selection').hidden=!l?.mask
    if(l?.mask&&$('maskPreview')){
      const item=previewItem({asset:l.mask},'Selection mask')
      $('maskPreview').innerHTML=thumbnail(item)
      bindThumbnails($('maskPreview'),[item])
    }
    if(!$('multiSelect')) return
    const group=l?.mask&&jobs.find(j=>j.request.target===l.id&&j.result?.mask===l.mask&&j.result.instances?.length>1)?.result
    $('multiSelect').hidden=!group
    if(!group) return
    $('multiSelect').innerHTML=btn('chooseGroup','Choose from '+group.instances.length+' objects')
    $('chooseGroup').onclick=()=>s.objects.reviewMatches(l,group)
  }
  for(const [key,name] of Object.entries(tools)){
    if(['split','plan'].includes(key)) $('rail').append(document.createElement('hr'))
    const el=document.createElement('button')
    el.dataset.tool=key
    const description=()=>key==='move'&&document.documentElement.classList.contains('magic')?'Pointer · '+tips.move:tips[key]
    el.setAttribute('aria-description',tips[key])
    const showTip=()=>{
      const box=el.getBoundingClientRect()
      tip.textContent=description()
      el.setAttribute('aria-description',tip.textContent)
      tip.hidden=false
      const bottom=window.matchMedia('(max-width:680px)').matches
      const x=bottom?box.left+(box.width-tip.offsetWidth)/2:box.right+12
      const y=bottom?box.top-tip.offsetHeight-10:box.top+(box.height-tip.offsetHeight)/2
      tip.style.left=Math.max(6,Math.min(x,innerWidth-tip.offsetWidth-6))+'px'
      tip.style.top=Math.max(6,Math.min(y,innerHeight-tip.offsetHeight-6))+'px'
    }
    el.onpointerenter=e=>{if(e.pointerType==='mouse') showTip()}
    el.onfocus=()=>{if(el.matches(':focus-visible')) showTip()}
    el.onpointerleave=el.onblur=hideTip
    el.innerHTML=key==='move'?'<span class="classicOnly">'+icon(key)+'</span><span class="classicOnly">Pointer</span>'+
      '<img class="magicOnly" src="web/v2/wand.svg" alt="" width="20" height="20"><span class="magicOnly">Wand</span>':icon(key)+esc(name)
    el.onclick=async()=>{
      hideTip()
      if(key==='brush') s.erase=false
      if((key==='edit'||key==='brush')&&s.pick) return s.objects.edit(key)
      if(key==='text'){
        s.setTool('move')
        await s.add(lettering(s.doc,'Your text'))
        s.editText()
      }else s.setTool(s.tool===key?'move':key)
    }
    $('rail').append(el)
  }
  $('reference').onchange=async e=>{
    const f=e.target.files[0]
    e.target.value=''
    if(!f) return
    const pic=await upload(f)
    reference=pic.asset
    if($('refImage')) displayRef()
  }
}
function displayRef(){
  $('refImage').innerHTML=reference?'<img src="'+assetURL(reference)+'">'+btn('forgetRef','Remove reference'):''
  if(reference) $('forgetRef').onclick=()=>{reference=null;displayRef()}
}
function drawForm(key,l){
  const selection='<div id="selection"><h3>Saved selection</h3><div id="maskPreview"></div>'+row(btn('extract','Copy cutout')+btn('lift','Lift & repair')+btn('clear','Clear'))+'</div>'
  const refs=row(btn('ref','Add reference'))+'<div id="refImage"></div>'
  if(key==='image') return '<p>Drop images onto the canvas or paste from your clipboard.</p>'+btn('import','Choose files',true)+row(btn('fromGallery','WanGP gallery')+btn('fill','Solid color')+btn('createImage','Generate picture'))
  if(key==='brush') return '<p>Paint over the area to change on <b>'+esc(l.name)+'</b>. Only the green area will be repaired.</p>'+
    row(btn('paint','Paint')+btn('eraseBrush','Erase')+btn('clear','Clear mask'))+
    '<div class="brushControl"><label class="variations" for="brushSize">Brush size <output id="diameter"></output></label>'+
    '<input type="range" min="1" max="'+Math.ceil(Math.max(200,l.w/2,l.h/2))+'" value="'+s.brush+'" id="brushSize"></div>'+
    '<label>Replacement (optional)<textarea id="prompt" rows="3" maxlength="3000" placeholder="Leave blank to restore the background"></textarea></label>'+
    btn('run','Repair area',true)+variations()+
    '<div id="selection"><h3>Current mask</h3><div id="maskPreview"></div>'+row(btn('openEdit','Edit selection')+btn('extract','Copy cutout')+btn('lift','Lift & repair'))+'</div>'
  if(key==='select') return '<p>Enter a name to find several objects. For one object, click to include and Alt-click to exclude.</p>'+
    row('<small id="points">No points</small>'+btn('clearPoints','Clear points'))+
    promptField('e.g. person or bicycle')+'<div id="objectLimit"><label class="variations" for="maxObjects">Max objects <output id="maxCount">8</output></label>'+
    '<input type="range" min="1" max="32" value="8" id="maxObjects"></div>'+btn('run','Select with SAM 3.1',true)+
    '<div class="row wrap" hidden id="multiSelect"></div>'+
    row(btn('subject','Auto subject')+btn('matte','Fibo matte'))+selection+
    row(btn('refine','Brush')+btn('openEdit','Edit selection'))+'<p>Lift & repair rebuilds the background with Qwen or Ming. Review it before keeping the layers.</p>'
  if(key==='edit') return '<p>'+(l.mask?'Only the highlighted area will change.':l.pose?'The edit will create a flat copy. The original 3D layer stays in the stack.':l.isolated?'Editing this object inside its outline.':'Editing the entire layer. Select a region to protect everything else.')+'</p>'+
    row(btn('refine','Paint mask')+btn('auto','Select object'))+
    picker+promptField('Give the jacket a blue denim texture')+refs+(l.mask?toggle('smartEdit','Smart edges · Blend inside selection'):'')+variations()+btn('run','Generate edit',true)+
    '<div id="selection">'+row(btn('erase','Erase & repair')+btn('lift','Lift & repair')+btn('clear','Clear mask'))+'</div>'
  if(key==='pin') return '<p>Click to place a circle or drag to draw one. Drag its edge to resize or the center to move.</p>'+picker+
    '<label class="variations" for="radius">Radius <output id="radiusValue">'+s.pinRadius+' px</output></label>'+
    '<input type="range" min="8" max="'+Math.max(100,Math.ceil(Math.max(s.doc.width,s.doc.height)/2))+'" value="'+s.pinRadius+'" id="radius">'+
    promptField('Add a small orange tent')+refs+variations()+btn('run','Generate object',true)
  if(key==='split') return '<p>Splitting <b>'+esc(l.name.trim().replace(/\.$/,''))+'</b>. '+(isObject(l)?
    'This cutout already has its own layer. Name the smaller parts you want to separate. To split the whole scene, select the original photo.':
    'Separate the photo into movable layers. The original stays in the stack as a hidden backup.')+'</p>'+
    model(splitters)+'<label>Number of layers<input type="number" min="2" max="12" value="3" id="quantity"></label>'+
    promptField('Optional for Ming. One layer per line, front to back. Names override the count.')+options()+btn('run','Separate layers',true)
  if(key==='plan') return '<div class="row deepyModes" role="group" aria-label="Deepy mode">'+
    '<button id="suggest" class="grow" aria-pressed="true">Suggest</button><button id="execute" class="grow" aria-pressed="false">Execute</button></div>'+
    '<p id="modeHelp"></p>'+
    '<section id="resumePlans"></section>'+instructionField()+'<section id="suggestOptions">'+toggle('layerInfo','Use layer information')+
    '<p>Share names, text and layout. Turn off to target only the selected layer or add text.</p>'+
    toggle('inspect','Inspect a picture of the canvas')+
    '<p>Send a canvas preview to the visual inspector. Configured engines may be remote.</p></section>'+
    '<section id="executeOptions" hidden>'+refs+'<p>Uses layer information and sends each preview for visual inspection. Configured engines may be remote.</p>'+
    '<details><summary>What runs automatically?</summary><p>Up to 8 steps using your model defaults. Models may download. Generated files stay in the image workspace even if you discard the draft. Keep this image open. Esc stops the run.</p></details></section>'+
    '<p class="warn" id="reason"></p>'+btn('run','Propose edits',true)+'<section id="draftProgress"></section>'
  if(key==='generate') return '<p>Create a new layer at the canvas aspect ratio.</p>'+picker+promptField('Describe the picture to add')+variations()+btn('run','Create picture',true)
  if(key==='expand') return '<p>Extend the composition with Qwen. Set extra space as a percentage of the current canvas.</p>'+
    ['Top','Bottom','Left','Right'].map((edge,i)=>'<label>'+edge+' %<input type="number" min="0" max="100" id="edge'+i+'" value="'+(i<2?0:20)+'"></label>').join('')+
    promptField('Optional. Describe what should continue outside the frame.')+options()+btn('run','Preview borders',true)
  const scaleTip='<div id="scalePanel"><label class="variations" for="multiplier">Multiplier <output id="scaleValue"></output></label>'+
    '<input type="range" min="1.05" step="0.05" value="2" max="4" id="multiplier"><p id="scaleTip"></p></div>'
  if(key==='upscale') return '<p>Enlarge the visible composition and preserve its transparency. Keeping the result hides the original layers.</p>'+picker+scaleTip+btn('run','Preview upscale',true)
  if(key==='finish') return '<p>Use the visible composition. 3D and video jobs save to this image’s workspace.</p><label>Output<select id="finishType">'+choices(finishing)+'</select></label>'+
    picker+scaleTip+'<p id="meshTip" hidden>Use a single centered object on a transparent background. FLiTo is for non-commercial research.</p>'+
    '<div id="motion" hidden><p>The canvas supplies the first frame of the clip.</p>'+promptField('Describe the motion')+'</div>'+btn('run','Send to WanGP',true)
  return ''
}

function setupMultiplier(){
  const slider=$('multiplier'),select=$('template')
  let adjusted=false
  function show(){
    const scales=select.selectedOptions[0]?.dataset.scales?.split(',').map(Number)||[]
    const {width,height}=s.doc
    const possible=scales.filter(k=>width*height*k*k<=40000000&&Math.max(width,height)*k<=16384)
    const enabled=possible.length>0
    slider.disabled=$('run').disabled=!enabled
    if(!enabled){
      $('scaleValue').value='—'
      $('scaleTip').textContent='No supported size fits. Choose another upsampler or reduce the canvas.'
      return
    }
    slider.max=possible.at(-1)
    if(!adjusted) slider.value=select.selectedOptions[0].dataset.scale
    const k=slider.valueAsNumber,up=possible.find(scale=>scale>=k)
    $('scaleValue').value=k+'×'
    $('scaleTip').textContent=Math.round(width*k)+' × '+Math.round(height*k)+' px'+(up>k?' · '+up+'× then downsample':' · Native size')
  }
  slider.oninput=()=>{adjusted=true;show()}
  select.addEventListener('change',()=>{if(select.dataset.task==='upscale') show()})
}
export function showTool(){
  const key=s.tool,l=s.current(),el=$('tools')
  if(openStep&&(key!==openStep.change.action||l?.id!==openStep.change.id)) openStep=null
  reviewing=reviewDoc=null
  s.preview=null
  clearPreviewBar()
  for(const button of $('rail').querySelectorAll('button')) button.classList.toggle('active',button.dataset.tool===key)
  $('hint').textContent=''
  el.hidden=key==='move'||key==='placement'
  if(el.hidden){el.replaceChildren();return}
  if(key==='preview'){el.replaceChildren();return}
  if(key==='images') return projectImages()
  if(key==='history') return taskHistory()
  const invalid=raster.includes(key)&&(!l?.asset||l.locked||!l.visible)
  if(key==='pin') s.pinRadius=Math.max(8,Math.round(Math.min(s.doc.width,s.doc.height)*.14))
  el.innerHTML=heading(actions[key])+(invalid?'<p>Choose an unlocked, visible picture layer in the stack to use this tool.</p>':drawForm(key,l))
  $('closeTool').onclick=()=>s.setTool('move')
  if(openStep){
    const {plan,index}=openStep
    el.firstElementChild.insertAdjacentHTML('afterend',btn('backToPlan','‹ Back to suggestions'))
    $('closeTool').onclick=$('backToPlan').onclick=()=>resumePlan(plan,index)
  }
  if(invalid) return
  if(key==='brush') $('hint').textContent=matchMedia('(pointer:coarse)').matches?'Erase removes paint · Pan moves the view':'Right-drag to erase · Space + drag to pan'
  if(key==='pin') $('hint').textContent='Click or drag anywhere on the canvas'
  if($('choices')){
    setupChoices(key)
    const run=$('run'),label=run.textContent
    $('draft').onchange=e=>run.textContent=e.target.checked?'Generate draft':label
  }
  if(key==='select'){
    $('hint').textContent='Click to include · Alt-click to exclude'
    $('maxObjects').oninput=e=>$('maxCount').value=e.target.value
  }
  if($('prompt')){
    $('prompt').value=drafts[key]||''
    $('prompt').oninput=e=>drafts[key]=e.target.value
  }
  const bind=(id,fn)=>{if($(id)) $(id).onclick=fn}
  bind('import',()=>$('upload').click())
  bind('createImage',()=>s.setTool('generate'))
  bind('fromGallery',s.showGallery)
  bind('fill',async()=>{
    await s.add(layer('solid','Color',s.doc,{color:'#37596b'}))
    s.setTool('move')
    $('side').classList.add('open')
  })
  if(key==='plan'){
    resumeButtons()
    setupDeepyOptions()
    bindInstructions()
    function mode(run){
      $('suggest').setAttribute('aria-pressed',String(!run))
      $('execute').setAttribute('aria-pressed',String(run))
      $('suggestOptions').hidden=run
      $('resumePlans').hidden=run
      $('executeOptions').hidden=!run
      $('modeHelp').textContent=run?'Deepy runs tools, checks the results and corrects the draft. Review before keeping it.':'Review suggested edits. You decide which steps to apply and when to run a model.'
      $('run').innerHTML=run?'<span><span class="magicOnly">Cast · </span>Execute on draft</span>':'Propose edits'
    }
    $('suggest').onclick=()=>mode(false)
    $('execute').onclick=()=>mode(true)
    const active=jobs[0]?.state==='running'?jobs[0]:null
    mode(active?.request.action==='execute')
    if(active) deepyBusy(active)
    const run=$('run')
    run.disabled=true
    api('deepy').then(r=>{
      if(!run.isConnected) return
      reason=r.reason
      $('reason').textContent=reason
      run.disabled=!!reason||jobs[0]?.state==='running'
    }).catch(e=>notify(e.message))
  }
  if(el.querySelector('#template')){
    if($('scalePanel')) setupMultiplier()
    if(key==='finish') $('finishType').onchange=()=>{
      const action=$('finishType').value
      $('scalePanel').hidden=action!=='upscale'
      $('run').disabled=false
      $('motion').hidden=action!=='video'
      $('meshTip').hidden=action!=='mesh'
      setTemplate(action)
    }
    setTemplate(key==='finish'?'upscale':key)
  }
  if(key==='brush'){
    const mode=erase=>{
      setPan(false)
      s.erase=erase
      $('paint').setAttribute('aria-pressed',String(!erase))
      $('eraseBrush').setAttribute('aria-pressed',String(!!erase))
      $('paint').classList.toggle('active',!erase)
      $('eraseBrush').classList.toggle('active',!!erase)
    }
    mode(s.erase)
    bind('paint',()=>mode(false))
    bind('eraseBrush',()=>mode(true))
    const slider=$('brushSize')
    slider.oninput=()=>{
      s.brush=slider.valueAsNumber
      $('diameter').value=s.brush+' px'
      sizeBrush()
    }
    slider.oninput()
  }
  if(key==='pin') $('radius').oninput=e=>setPinRadius(e.target.value)
  if($('refImage')) displayRef()
  bind('ref',()=>$('reference').click())
  bind('clearPoints',()=>{s.points=[];s.onPoints();redraw()})
  bind('clear',async()=>{
    await flushMask()
    if(l!==s.current()) return
    l.mask=null
    s.commit()
    if(key!=='brush') showTool()
  })
  bind('refine',()=>s.setTool('brush'))
  bind('auto',()=>s.setTool('select'))
  bind('openEdit',()=>s.setTool('edit'))
  if($('extract')&&canCopyBack(l)) $('extract').textContent='Copy to original'
  bind('extract',async()=>{
    const picture=await cutout(l)
    await copyBack(l,positionFragment({...l,asset:picture.asset},picture))
  })
  for(const a of ['subject','matte','erase','lift']) bind(a,()=>submit(a))
  bind('run',()=>submit(key==='finish'?$('finishType').value:key==='brush'?'inpaint':key==='plan'&&$('suggestOptions').hidden?'execute':key))
  s.refreshMask()
}
// Keep Escape effective from the first save/upload through the POST response
// and the first queue event. Never cancel a different project's active job.
export async function startJob(req,prepareInputs,current=()=>true){
  if(awaiting||submitted||jobs[0]?.state==='running') return notify('A task is already running on this project.')
  const project=s.id,launch=awaiting={project,cancelled:false}
  const active=()=>!launch.cancelled&&s.id===project&&current()
  try{
    await s.save()
    if(!active()) return
    const revision=s.revision
    if(prepareInputs) await prepareInputs(active)
    if(!active()) return
    if(s.revision!==revision||s.dirty(true)) throw Error('The project changed. Submit the edit again.')
    const job=await api('jobs',{...req,project,revision})
    if(launch.cancelled){
      await api('projects/'+project+'/cancel/'+job.id,{})
      return
    }
    if(s.id===project){
      submitted=job.id
      return job
    }
  }finally{
    if(awaiting===launch) awaiting=null
  }
}
export function cancelTask(){
  const key=submitted||(jobs[0]?.state==='running'&&jobs[0].id)
  if(!key){
    if(!awaiting||awaiting.project!==s.id) return false
    awaiting.cancelled=true
    notify('Cancelled')
    return true
  }
  if(stopping===key) return true
  stopping=key
  if($('cancel')) $('cancel').disabled=true
  notify('Stopping…')
  api('projects/'+s.id+'/cancel/'+key,{}).catch(error=>{
    if(stopping!==key) return
    stopping=null
    if($('cancel')) $('cancel').disabled=false
    notify(error.message)
  })
  return true
}
async function submit(action){
  const l=s.current()
  if(s.tool==='brush'){
    await flushMask()
    if(l!==s.current()||s.tool!=='brush') return
    if(!l?.mask) return notify('Paint the area to repair first.')
  }
  const prompt=$('motion')?.hidden?'':$('prompt')?.value.trim()||''
  const inspect=action==='execute'||!!$('inspect')?.checked
  const req={action,target:l?.id,prompt,inspect,points:s.points.slice(),model:$('model')?.value||'auto',
    draft:!!$('draft')?.checked,seed:$('seed')?.value?Number($('seed').value):-1}
  if(action==='plan') req.layer_info=$('layerInfo').checked
  if(openStep&&action===openStep.change.action&&req.target===openStep.change.id){
    req.suggestion=[openStep.plan.id,openStep.index]
  }
  if(action==='execute'){
    const {edit,object3d,generate,upscale,video}=preferences()
    Object.assign(req,{model:s.defaultRepair,templates:{edit,object3d,generate,upscale,video},reference})
    $('draftProgress').replaceChildren()
  }
  if(['edit','pin','generate','upscale','mesh','video'].includes(action)){
    if($('template').disabled) return notify('Wait for the model choices to load.')
    req.template=$('template').value
  }
  if(action==='split'){
    req.count=Number($('quantity').value)
    if(!$('quantity').checkValidity()||req.count<2) return notify('Choose between 2 and 12 layers.')
  }
  if(action==='expand') req.margins=[0,1,2,3].map(i=>Number($('edge'+i).value))
  if(action==='pin'){
    if(!req.points.length) return notify('Click a spot on the canvas first.')
    req.target=null
  }
  if(['pin','generate','edit','inpaint'].includes(action)) req.choices=Number($('choices').value)
  if(action==='upscale') req.multiplier=$('multiplier').valueAsNumber
  if(action==='edit'&&$('smartEdit')?.checked) req.smart_edges=true
  if(action==='select'&&!prompt&&!req.points.length) return notify('Click an object or name what to select.')
  if(action==='select'&&prompt&&!req.points.length) req.max_objects=$('maxObjects').valueAsNumber
  if(['plan','execute','pin','generate','edit','video'].includes(action)&&!prompt) return notify('Write an instruction first.')
  if(['lift','erase'].includes(action)){
    req.model=s.defaultRepair
    req.prompt=''
  }
  if(['lift','erase','edit','inpaint'].includes(action)) req.mask=l.mask
  if(['edit','pin'].includes(action)) req.reference=reference
  const id=s.id,radius=s.pinRadius
  const button=$('run')
  $('taskError')?.remove()
  const original=button?.innerHTML
  if(button){button.disabled=true;button.textContent='Preparing…'}
  try{
    const job=await startJob(req,async active=>{
      if(action==='pin') req.mask=await pinMask(s.doc,req.points[0],radius)
      if(active()&&(inspect||['upscale','vector','mesh','video','expand','pin'].includes(action))){
        const picture=await flatten(s.doc,inspect?1024:Infinity,action==='execute'?l:null)
        if(active()) req.source=(await upload(picture)).asset
      }
    })
    if(!job) return
    pending={id:job.id,button}
    // A cached mask can finish before the POST or its first progress event.
    // Reconcile with the server instead of replacing a completed take with "running".
    const list=await api('projects/'+id+'/jobs')
    if(s.id===id) checkJobs(list)
  }finally{
    if(button){
      button.disabled=(action==='upscale'&&!!$('multiplier')?.disabled)||(s.tool==='plan'&&jobs[0]?.state==='running')
      button.innerHTML=original
    }
  }
}

export function toolState(){
  const tool=s.tool,points=s.points,radius=s.pinRadius,resume=s.resumePreview
  const fields=[...$('tools').querySelectorAll('input[id],select[id]')].filter(el=>el.id!=='template').map(el=>[el.id,el.value,el.checked])
  const step=openStep
  return {drafts,reference,pending:pending?.id,resume:()=>{
    if(resume&&['placement','preview'].includes(tool)) return resume()
    if(['move','placement','preview'].includes(tool)) return
    openStep=step
    s.setTool(tool)
    s.points=points
    s.onPoints()
    if(tool==='pin') setPinRadius(radius)
    for(const [id,value,checked] of fields){
      const el=$(id)
      if(!el||id==='choices'||Object.hasOwn(deepyOptions,id)) continue
      el.value=value
      if(el.type==='checkbox') el.checked=checked
      if(['draft','finishType'].includes(id)) el.dispatchEvent(new Event('change'))
      if(['maxObjects','multiplier','brushSize'].includes(id)) el.dispatchEvent(new Event('input'))
    }
  }}
}
export function resetJobs(previous){
  jobs=[]
  readyId=reviewing=reviewDoc=awaiting=submitted=stopping=openStep=null
  drafts=previous?.drafts||{}
  reference=previous?.reference
  pending=previous?.pending?{id:previous.pending}:null
  $('status').hidden=true
  $('review').querySelector('i').hidden=true
}
export function updateProgress(data){
  if(jobs[0]?.id===data.id&&jobs[0].state==='running'){
    checkJobs([{...jobs[0],...data},...jobs.slice(1)])
  }
}
function deepyBusy(job){
  const running=job.state==='running'
  $('run').disabled=running||!!reason
  if(running&&job.request.action==='execute'){
    if(!$('suggestOptions').hidden) $('execute').click()
    if(!$('prompt').value) $('prompt').value=job.request.prompt
  }
  $('suggest').disabled=$('execute').disabled=running
  $('prompt').readOnly=running
  $('openInstructions').disabled=running
  $('saveInstruction').disabled=running
  if(!running) $('draftProgress').replaceChildren()
}
export function checkJobs(next){
  const before=jobs[0],job=next[0]
  jobs=next
  if($('resumePlans')&&(before?.id!==job?.id||before?.state!==job?.state)) resumeButtons()
  if(!job) return
  const el=$('status')
  const running=job.state==='running'
  if(s.tool==='plan'&&$('run')&&(before?.id!==job.id||before.state!==job.state)) deepyBusy(job)
  if(running&&job.frame) renderDraft(job,compose)
  if(next.some(item=>item.id===submitted)) submitted=null
  if(!running&&job.id===stopping){
    stopping=null
    notify(job.state==='cancelled'?'Cancelled':'This task has already finished.')
  }
  const handled=!running&&s.objects.complete(job)
  const completed=pending&&next.find(item=>item.id===pending.id&&item.state!=='running')
  if(completed){
    const here=pending.button?.isConnected
    pending=null
    if(here&&completed===job&&job.state!=='cancelled'){
      readyId=job.id
      el.hidden=$('review').querySelector('i').hidden=true
      if(job.state==='error'){
        const error=document.createElement('p')
        error.id='taskError'
        error.className='warn'
        error.setAttribute('role','alert')
        error.textContent=job.message
        $('run').before(error)
        error.scrollIntoView({block:'nearest'})
        return
      }
      const {request:req,result}=job
      if(result.mask&&(!req.suggestion||result.instances?.length>1)&&req.revision===s.revision&&!s.dirty()&&req.target===s.selected){
        return showSelection(job)
      }
      return review(job)
    }
  }
  if(running) {
    el.hidden=false
    if(!$('cancel')){
      el.innerHTML='<div class="row"><span class="grow"></span>'+btn('cancel','Cancel')+'</div><progress max="100"></progress>'
    }
    el.querySelector('span').textContent=job.message
    const meter=el.querySelector('progress')
    meter.hidden=typeof job.progress!=='number'
    if(!meter.hidden) meter.value=job.progress
    $('cancel').title='Cancel this task (Esc)'
    $('cancel').disabled=stopping===job.id||job.message==='Stopping'
    $('cancel').onclick=cancelTask
  }else if(job.id!==readyId){
    readyId=job.id
    el.hidden=true
    $('review').querySelector('i').hidden=handled||job.state!=='ready'||!['pin','edit','generate'].includes(job.request.action)
    if((before||completed)&&!handled&&job.state!=='cancelled'){
      el.hidden=false
      el.innerHTML='<div class="row"><span class="grow">'+esc(actions[job.request.action])+(job.state==='ready'?' ready':' failed')+'</span>'+
        btn('showResult',job.state==='ready'?'Preview':'Details')+btn('hideResult',icon('close'))+'</div>'
      $('showResult').onclick=()=>review(job)
      $('hideResult').onclick=()=>el.hidden=true
    }
  }
  if(s.tool==='history') taskHistory()
  else if(s.tool==='images'&&before?.state==='running'&&!running) projectImages()
  else if(reviewing===job.id&&before?.state==='running'&&!running) review(job)
}
async function showSelection(job){
  const {request:req,result}=job
  const l=s.current(),button=$('run')
  if(req.max_objects&&result.instances?.length>1){
    const link=linkedStep(req)
    return s.objects.reviewMatches(l,result,link?built=>keepSteps(link.plan,[link.index],built,req):null)
  }
  await prepare({layers:[{mask:result.mask}]})
  if(!button?.isConnected||l!==s.current()||req.revision!==s.revision||s.dirty()){
    return notify('Selection saved in Task history under Versions.')
  }
  l.mask=result.mask
  s.commit()
  s.refreshMask()
  redraw()
  notify('Selection ready. Edit it, copy the cutout or refine it with the brush.')
}
function taskHistory(){
  $('tools').innerHTML=heading('Task history')+(jobs.length?'':'<p>No recent tasks.</p>')+
    jobs.map((job,i)=>'<button class="record" data-job="'+i+'"><span>'+esc(actions[job.request.action])+' · v'+job.request.revision+'</span><small>'+esc(job.state)+'</small></button>').join('')
  $('closeTool').onclick=()=>s.setTool('move')
  for(const el of $('tools').querySelectorAll('[data-job]')) el.onclick=()=>review(jobs[el.dataset.job])
}
async function projectImages(){
  $('review').querySelector('i').hidden=true
  $('tools').innerHTML=heading('Project images')+'<section id="pictures"></section>'
  $('closeTool').onclick=()=>s.setTool('move')
  const section=$('pictures')
  const images=await api('projects/'+s.id+'/jobs?pictures=true')
  if(!section.isConnected) return
  if(!images.length){
    section.innerHTML='<p>Pictures from Create, Edit and Place will appear here.</p>'
    return
  }
  const items=images.map(job=>previewItem(job.result.items[0],actions[job.request.action]+' · v'+job.request.revision))
  section.innerHTML='<p>Click a picture to zoom. Click its label to use it on the canvas.</p><div class="grid">'+images.map((job,i)=>
    '<div>'+thumbnail(items[i])+'<button class="full usePicture" title="'+esc(job.request.prompt)+'">'+
    esc(items[i].name)+(job.result.alternatives?' · '+(1+job.result.alternatives.length)+' choices':'')+'</button></div>').join('')+'</div>'
  bindThumbnails(section,items)
  section.querySelectorAll('.usePicture').forEach((el,i)=>el.onclick=()=>review(images[i]))
}
function clearPreviewBar(){
  s.placing=s.previewPick=s.previewMask=s.browse=s.resumePreview=null
  $('placementEdges').hidden=true
  $('objectPreview').hidden=true
  $('objectPreview').replaceChildren()
  $('smartPlacement').onchange=null
  $('alternatives').hidden=true
  $('choiceThumbs').replaceChildren()
  $('prevChoice').onclick=$('nextChoice').onclick=null
  $('keepPreview').onclick=$('dismissPreview').onclick=$('extractPreview').onclick=null
  $('previewBar').hidden=true
  $('previewBar').classList.remove('picking')
}
function originalRequest(l){
  return l?.recipe&&jobs.find(j=>j.id===l.recipe)?.request
}
export function canCopyBack(l){
  const req=originalRequest(l)
  return req?.action==='edit'||(req?.action==='generate'&&s.doc.layers.some(item=>item!==l&&item.visible))
}
export async function copyBack(source,subject,link){
  const doc=structuredClone(s.doc)
  if(source&&canCopyBack(source)){
    const req=originalRequest(source)
    doc.layers.find(l=>l.id===source.id).visible=false
    const original=doc.layers.find(l=>l.id===req.target)
    if(req.action==='edit'&&original) original.visible=true
  }
  const name=subject===s.pick?.subject&&subject.name!=='Object'?subject.name:'Cutout'
  const item={...subject,id:uid(),name,isolated:true,mask:null,pose:null,recipe:null}
  doc.layers.push(item)
  await previewPlacement(doc,item.id,'Place object',link)
}

// Keep all placement changes in a temporary scene until the user accepts.
export async function previewPlacement(doc,id,label='Place object',link){
  const original=s.doc
  s.setTool('placement')
  const item=doc.layers.find(l=>l.id===id)
  s.preview=doc
  $('previewTitle').textContent='Drag to position'
  $('extractPreview').hidden=true
  const accept=$('keepPreview'),cancel=$('dismissPreview')
  accept.textContent=label
  accept.disabled=true
  cancel.textContent=link?'Back to suggestions':'Cancel'
  cancel.onclick=()=>link?resumePlan(link.plan,link.index):s.setTool('move')
  $('previewBar').hidden=false
  fit()
  try{
    await prepare(doc)
  }catch(error){
    if(s.preview===doc) s.setTool('move')
    throw error
  }
  if(s.preview!==doc) return
  s.placing=item
  s.resumePreview=()=>previewPlacement(doc,id,label,link)
  if(isObject(item)){
    $('placementEdges').hidden=false
    $('smartPlacement').checked=!!item.smart_edges
    $('smartPlacement').onchange=e=>{
      item.smart_edges=e.target.checked
      redraw()
    }
  }
  redraw()
  accept.disabled=false
  accept.onclick=async()=>{
    if(s.doc!==original||s.preview!==doc) return
    if(link) return keepSteps(link.plan,[link.index],{doc,id},link.req)
    await s.replace(doc,id)
    s.setTool('move')
  }
}

function previewBar(job,built,link){
  const {request:req}=job
  const el=$('previewBar'),copy=$('extractPreview')
  const title=$('previewTitle')
  const item=built.doc.layers.find(l=>l.id===built.id)
  const label=req.draft?'Draft':actions[req.action]
  title.textContent=label
  $('keepPreview').disabled=false
  $('keepPreview').textContent=$('apply').textContent
  $('keepPreview').onclick=()=>$('apply').click()
  $('dismissPreview').onclick=()=>{
    if(!s.previewPick) return $('dismiss').click()
    s.objects.clear()
    s.previewPick=null
    title.textContent=label
    el.classList.remove('picking')
    $('dismissPreview').textContent='Cancel'
  }
  $('dismissPreview').textContent='Cancel'
  copy.hidden=!['generate','edit'].includes(req.action)
  copy.onclick=async()=>{
    if(req.mask){
      const pic=await api('pick',{asset:item.asset,mask:req.mask})
      if(s.preview===built.doc) await copyBack(null,positionFragment({...item,asset:pic.asset},pic),link)
      return
    }
    if(item.isolated) return copyBack(null,item,link)
    el.classList.add('picking')
    $('dismissPreview').textContent='Back'
    title.textContent='Click an object to copy it to the original canvas'
    s.previewPick={layer:item,select:async point=>{
      if(s.picking) return
      title.textContent='Selecting with SAM 3.1…'
      const cut=await s.objects.extract(item,point)
      if(s.preview!==built.doc||!s.previewPick) return
      if(cut) await copyBack(null,cut,link)
      else title.textContent='Click the object again or go back'
    }}
  }
  el.hidden=false
}
function applyPlan(doc,changes){
  let selected
  for(const change of changes){
    if(change.action) continue
    const l=change.id?doc.layers.find(item=>item.id===change.id):lettering(doc,change.text)
    if(!l||l.locked) throw Error('A planned layer is missing or locked.')
    selected=l.id
    if(!change.id) doc.layers.push(l)
    for(const k of ['opacity','rotation','brightness','contrast','warmth','saturation','text','color','shadow','flipX','flipY','visible','smart_edges','blend','font','bold','align']) if(k in change) l[k]=change[k]
    if('x' in change) l.x=change.x*doc.width
    if('y' in change) l.y=change.y*doc.height
    if(change.scale){l.w*=change.scale;l.h*=change.scale}
    if(change.width) l.w=change.width*doc.width
    if(change.height) l.h=change.height*doc.height
    if(change.rename) l.name=change.rename
    if(change.position){
      doc.layers.splice(doc.layers.indexOf(l),1)
      doc.layers.splice(change.position-1,0,l)
    }
  }
  return selected
}
function splitName(parent,req,result,pic,i){
  if(req.model==='ming'){
    const names=req.prompt.split('\n').map(n=>n.trim()).filter(Boolean)
    if(names.length===1) names.push('')
    const name=names.reverse()[pic.part??i]
    if(name) return name.slice(0,100)
  }
  const base=parent.trim().replace(/\.$/,'')
  const number=result.items.length-i
  if(/\bPart \d+(?:\.\d+)*$/i.test(base)) return base.slice(0,124)+'.'+number
  if(result.cutout) return base.slice(0,116)+' · Part '+number
  if(result.items.length===2) return i?'Subject':'Rebuilt background'
  return 'Part '+number
}
export function compose(job,changes,base=s.doc){
  if(job.result.draft) return {doc:structuredClone(job.result.draft),id:job.result.selected}
  const doc=structuredClone(base)
  const {request:req,result}=job
  const l=doc.layers.find(item=>item.id===req.target)
  let id=l?.id
  if(result.changes){
    id=applyPlan(doc,changes)??changes[0]?.id??id
  }
  else if(result.mask) l.mask=result.mask
  else if(result.items){
    const layers=result.items.map((pic,i)=>{
      const copy=layer('image',actions[req.action],doc,{asset:pic.asset,recipe:job.id})
      if(['edit','inpaint','erase','split','lift'].includes(req.action)||(req.action==='pin'&&!req.source)){
        if(l) for(const k of ['x','y','w','h','rotation','flipX','flipY']) copy[k]=l[k]
        if(req.action!=='pin'){
          for(const k of ['opacity','blend','brightness','contrast','saturation','warmth','shadow']) copy[k]=l[k]
        }
      }
      if(req.action==='split') copy.name=splitName(l.name,req,result,pic,i)
      if(req.action==='inpaint'||(req.action==='edit'&&l.isolated)) copy.name=l.name
      if(['edit','inpaint'].includes(req.action)&&l.smart_edges) copy.smart_edges=true
      if(req.action==='lift') copy.name=i?'Subject':'Repaired background'
      if(req.action==='pin') copy.name=req.prompt.slice(0,64)
      copy.isolated=req.action==='pin'||(req.action==='lift'&&i>0)||(req.action==='split'&&(!!result.cutout||i>0))||(['edit','inpaint'].includes(req.action)&&!!l.isolated)
      return positionFragment(copy,pic)
    })
    id=layers.at(-1).id
    if(req.action==='expand'){
      const pic=result.items[0]
      for(const item of doc.layers){item.x+=result.dx;item.y+=result.dy}
      doc.width=pic.width
      doc.height=pic.height
      Object.assign(layers[0],{x:pic.width/2,y:pic.height/2,w:pic.width,h:pic.height})
      doc.layers.unshift(...layers)
    }else if(req.action==='upscale'){
      const pic=result.items[0]
      const x=pic.width/doc.width,y=pic.height/doc.height
      // The accepted raster already contains the visible stack, including partial alpha.
      for(const item of doc.layers) item.visible=false
      for(const item of [...doc.layers,...layers]){
        item.x*=x;item.w*=x;item.y*=y;item.h*=y
      }
      doc.width=pic.width
      doc.height=pic.height
      doc.layers.push(...layers)
    }else if(['generate','pin'].includes(req.action)) doc.layers.push(...layers)
    else if(result.cutout){
      l.visible=false
      doc.layers.push(...layers)
    }else if(['lift','split'].includes(req.action)){
      l.visible=false
      doc.layers.splice(doc.layers.indexOf(l)+1,0,layers[0])
      doc.layers.push(...layers.slice(1))
    }else{
      l.visible=false
      doc.layers.splice(doc.layers.indexOf(l)+1,0,...layers)
    }
  }
  return {doc,id}
}
function resumeButtons(){
  const plans=jobs.filter(j=>j.result?.changes&&remaining(s.doc,j)>0)
  const section=$('resumePlans')
  section.replaceChildren()
  const older=document.createElement('details')
  older.innerHTML='<summary>Earlier suggestions ('+(plans.length-1)+')</summary>'
  for(const plan of plans){
    const button=document.createElement('button')
    button.className='record resumePlan'
    button.title=plan.request.prompt||plan.result.changes[0].name
    button.innerHTML='<span>Resume suggestions · '+remaining(s.doc,plan)+' left</span><small class="ellipsis">'+
      esc(button.title)+'</small>'
    button.onclick=()=>resumePlan(plan)
    if(plan===plans[0]) section.append(button)
    else older.append(button)
  }
  if(plans.length>1) section.append(older)
}
function linkedStep(req){
  if(!req.suggestion) return
  const [key,index]=req.suggestion
  const plan=jobs.find(j=>j.id===key)
  if(plan?.result?.changes?.[index]?.action===req.action) return {plan,index,req}
}
function openTool(plan,index,change){
  s.setTool('move',true)
  s.choose(change.id)
  drafts[change.action]=change.prompt
  openStep={plan,index,change}
  s.setTool(change.action,true)
}
async function resumePlan(plan,focus,back=''){
  await s.save()
  if(s.id!==plan.request.project) return
  const recover=async()=>{
    const record=await api('projects/'+s.id+'/fork/'+plan.id,{})
    await s.open(record)
    const [copy]=await api('projects/'+record.id+'/jobs')
    if(s.id===record.id) await review(copy)
  }
  suggestions(s,plan,{compose,openTool,keep:keepSteps,recover,back,focus})
}
async function keepSteps(plan,indices,{doc,id},req){
  const replacements=req&&doc.layers.filter(l=>!s.doc.layers.some(old=>old.id===l.id)).map(l=>l.id)
  markApplied(doc,plan,indices,req?.target,replacements)
  await s.replace(doc,id)
  if(!remaining(doc,plan)){
    s.setTool('move',true)
    return notify('All suggestions applied.')
  }
  const next=plan.result.changes.findIndex((_,i)=>i>indices.at(-1)&&!doc.suggestions[plan.id].applied.includes(i))
  await resumePlan(plan,next)
}
async function review(job,index=0,placements=[],back=s.tool==='images'?'images':s.tool==='history'?'history':'',smartEdges=false,link=linkedStep(job.request)){
  if(job.result?.changes) return resumePlan(job,undefined,back)
  const results=[job.result,...(job.result?.alternatives||[])]
  const selected={...job,result:results[index]}
  if(job.state!=='running') $('status').hidden=true
  if(job.request.action==='pin'&&selected.result?.items?.length){
    const built=placements[index]??=compose(selected)
    built.doc.layers.find(l=>l.id===built.id).smart_edges=smartEdges
    await previewPlacement(built.doc,built.id)
    if(s.preview!==built.doc) return
    const items=results.map((r,i)=>previewItem(r.items[0],'Place '+(i+1)))
    $('objectPreview').hidden=false
    $('objectPreview').innerHTML=thumbnail(items[index])
    $('objectPreview').querySelector('.viewPicture').onclick=()=>viewPictures(items,index)
    if(results.length===1) fit()
    if(job.request.choices>results.length) notify('SAM isolated '+results.length+' of '+job.request.choices+' additions.')
  }else{
    await reviewResult(selected,back,index,results,link)
    if(reviewing!==job.id||!s.preview) return
  }
  const placed=s.placing
  // Tabs can reopen a preview before the project's task history arrives.
  s.resumePreview=()=>review(job,index,placements,back,placed?.smart_edges,link)
  if(results.length<2) return
  // Keep the zoom and pan while comparing fine details. Decode the next
  // candidate before switching, so the original scene never flashes through.
  const choose=async i=>{
    const next=(i+results.length)%results.length
    await prepare({layers:results[next].items})
    if(s.browse!==browse||s.previewPick) return
    const restore=saveView()
    await review(job,next,placements,back,s.placing?.smart_edges,link)
    if(s.browse) restore()
  }
  const browse=step=>choose(index+step)
  s.browse=browse
  $('prevChoice').onclick=()=>s.browse(-1)
  $('nextChoice').onclick=()=>s.browse(1)
  $('choicePosition').textContent=(index+1)+' / '+results.length
  $('choiceThumbs').innerHTML=results.map((r,i)=>
    '<button aria-label="Choice '+(i+1)+'" aria-pressed="'+(i===index)+'" title="Choice '+(i+1)+' · Seed '+r.seed+'">'+
    '<img src="'+assetURL(r.items[0].asset)+'" alt=""></button>').join('')
  const views=results.map((r,i)=>previewItem(r.items[0],actions[job.request.action]+' '+(i+1)))
  Array.from($('choiceThumbs').children).forEach((el,i)=>el.onclick=()=>i===index?viewPictures(views,i):choose(i))
  $('alternatives').hidden=false
  fit(job.request.action==='inpaint')
}
async function reviewResult(job,back,index,results,link){
  s.setTool('preview')
  reviewing=job.id
  const r=job.result,req=job.request
  const stale=req.revision!==s.revision||s.dirty()
  // A mask picked on a generated preview belongs to that image alone.
  const actionable=r&&(r.items||(r.mask&&!req.source)||r.mesh||r.draft)
  const pictures=r?.items||[]
  const reuse=stale&&pictures.length&&['generate','edit'].includes(req.action)
  let html=heading(actions[req.action])+'<p>'+esc(r?.message||job.message)+'</p>'
  if(r?.cutout) html+='<p>'+pictures.length+' separate parts. Transparent areas are preserved.</p>'
  if(req.prompt) html+='<p>'+esc(req.prompt)+'</p>'
  if(r?.seed!=null) html+='<p>Seed '+r.seed+'</p>'
  if(r?.multiplier) html+='<p>'+r.multiplier+'× · '+pictures[0].width+' × '+pictures[0].height+' px</p>'
  const views=(r?.mask?[{asset:r.mask}]:pictures).map((p,i)=>previewItem(p,actions[req.action]+' '+(i+1+index)))
  if(views.length) html+='<div class="grid">'+views.map(thumbnail).join('')+'</div>'
  if(r?.steps){
    html+='<h3>Steps and visual checks</h3>'
    for(const step of r.steps){
      const view=step.preview&&previewItem({asset:step.preview},step.name)
      if(view) views.push(view)
      html+='<div class="draftStep">'+(view?thumbnail(view):'')+'<div>'+esc(step.name)+
        (step.error?'<small class="warn">'+esc(step.error)+'</small>':'')+
        (step.inspection?'<details><summary>Inspection</summary><small>'+esc(step.inspection)+'</small></details>':'')+'</div></div>'
    }
  }
  if(['split','lift'].includes(req.action)&&!r?.cutout&&!stale&&pictures.length) html+=toggle('background','Check background alone')
  if(r?.svg) html+='<a class="primary" href="api/projects/'+s.id+'/download/'+job.id+'">Download SVG</a>'
  if(r?.mesh) html+='<a href="api/meshes/'+r.mesh+'" download="object.glb">Download textured GLB</a>'
  if(r?.media){
    const url='api/gallery/'+encodeURIComponent(r.media.id)+'?project='+req.project
    if(r.media.kind==='video') html+='<video class="full" src="'+url+'" controls playsinline preload="metadata"></video>'
    html+='<p>'+esc(r.media.name)+'</p><a class="primary" href="'+url+'&download=true" download>Download '+(r.media.kind==='3d'?'GLB':'video')+'</a>'
  }
  if(stale&&actionable){
    if(!reuse) html+='<p class="warn">This task belongs to an earlier revision.</p>'
    if(job.canFork) html+=btn('recover','Review in a copy',!reuse)
  }
  const accept={edit:'Use edited layer',inpaint:'Use repair',generate:'Add as new layer',upscale:'Use upscaled image',lift:'Keep layers',split:'Keep layers',erase:'Use repair',expand:'Expand canvas'}
  if(reuse) html+=btn('apply','Add as new layer',true)
  else if(!stale&&actionable) html+=btn('apply',r.draft?'Keep draft':r.mask?'Use selection':accept[req.action]||'Apply',true)
  if(['edit','generate'].includes(req.action)&&pictures.length) html+='<p>Keep the full image or choose <b>Copy object to original</b> above the canvas to add only the subject.</p>'
  html+=row((back?btn('back',back==='images'?'Images':'Task history'):'')+btn('dismiss',pictures.length||r?.draft?'Cancel':'Close'))
  $('tools').innerHTML=html
  if(results.length>1){
    const alternatives=results.map((r,i)=>previewItem(r.items[0],actions[req.action]+' '+(i+1)))
    $('tools').querySelector('.viewPicture').onclick=()=>viewPictures(alternatives,index)
  }else bindThumbnails($('tools'),views)
  if(back) $('back').onclick=()=>s.setTool(back)
  $('dismiss').onclick=$('closeTool').onclick=()=>s.setTool(req.action==='inpaint'&&!stale&&req.target===s.selected?'brush':'move')
  if(link){
    $('dismiss').textContent='Back to suggestions'
    $('dismiss').onclick=$('closeTool').onclick=()=>resumePlan(link.plan,link.index)
  }
  if($('recover')) $('recover').onclick=async()=>{
    await s.save()
    const record=await api('projects/'+s.id+'/fork/'+job.id,{})
    await s.open(record)
    const [proposal]=await api('projects/'+record.id+'/jobs')
    if(s.id===record.id) await review(proposal,index)
  }
  if(reuse){
    // Bring back an older image without replacing any of the current layers.
    const {asset,width,height}=pictures[0],doc=structuredClone(s.doc)
    const k=Math.min(doc.width/width,doc.height/height)
    const source=req.action==='edit'&&doc.layers.find(l=>l.id===req.target)
    const item=source?{...source,id:uid(),name:actions.edit,asset,visible:true,locked:false,pose:null,mask:null,recipe:job.id}:
      layer('image',actions[req.action],doc,{asset,w:width*k,h:height*k,recipe:job.id})
    doc.layers.push(item)
    const apply=$('apply')
    apply.disabled=true
    await prepare(doc)
    if(!apply.isConnected) return
    s.preview=doc
    apply.onclick=async()=>{await s.add(item);s.setTool('move')}
    apply.disabled=false
    previewBar(job,{doc,id:item.id})
    fit()
    return
  }
  if(stale||!actionable) return
  if(r.mesh){
    $('apply').textContent='Pose on canvas'
    $('apply').onclick=()=>s.objects.openMesh(job)
    return
  }
  async function preview(){
    $('apply').disabled=true
    const built=compose(job)
    if($('background')?.checked) for(const l of built.doc.layers) if(l.recipe===job.id&&l.asset!==pictures[0].asset) l.visible=false
    reviewDoc=built.doc
    s.previewMask=r.mask?req.target:r.draft&&built.doc.layers.some(l=>l.id===built.id&&l.mask)?built.id:null
    await prepare(built.doc)
    if(reviewing!==job.id||reviewDoc!==built.doc) return
    s.preview=built.doc
    if(pictures.length||r.draft) previewBar(job,built,link)
    $('compare').disabled=false
    $('apply').disabled=false
    fit(req.action==='inpaint')
  }
  if($('background')) $('background').onchange=preview
  $('apply').onclick=async()=>{
    if(req.revision!==s.revision||s.dirty()) throw Error('The project changed. Run the task again.')
    const {doc,id}=compose(job)
    if(link) return keepSteps(link.plan,[link.index],{doc,id},req)
    await s.replace(doc,id)
    s.setTool(r.mask?'brush':'move',req.action==='inpaint')
  }
  await preview()
}
