// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,api,clamp,modal,notify,uid} from './ui.js'
import {redraw,prepare,positionFragment,isObject,previewHole,discardPreview,finishDrag,bounds} from './canvas.js'
import {previewItem,thumbnail,bindThumbnails} from './previews.js'
import {matchContours} from './matches.js'
import {checkJobs,compose,canCopyBack,copyBack,startJob} from './tools.js'
import {picker,setTemplate} from './templates.js'

export function meshExport(layer,pose){
  const {front=[0,0],yaw,pitch}=pose
  return {name:layer.name,front_yaw:front[0],front_pitch:front[1],yaw,pitch,
    rotation:layer.rotation,flip_x:layer.flipX,flip_y:layer.flipY}
}

// A selection and a 3D pose are previews. Only a deliberate change enters the undo history.
export function objectTools(s){
  let mode=true, ticket, waiting
  function releasePreview(keep=[]){
    if(!s.pick) return
    for(const key of new Set([s.pick.subject.asset,s.pick.mask,s.pick.backdrop,s.pick.background.asset])){
      if(!keep.includes(key)&&!s.doc?.layers.some(l=>l.asset===key||l.mask===key)) discardPreview(key)
    }
  }
  function clear(){
    releasePreview()
    if(s.matches){
      s.matches=null
      $('matchBar').hidden=$('matchesPanel').hidden=true
      $('hint').textContent=s.tool==='select'?'Click to include · Alt-click to exclude':''
    }
    waiting?.done()
    ticket=waiting=s.picking=s.pick=null
    $('glb').onclick=null
    s.orbit?.dispose()
    s.orbit=null
    if(s.tool==='move') $('hint').textContent=''
    redraw()
  }
  function pointer(objects){
    mode=objects
    $('objects').classList.toggle('active',mode)
    $('whole').classList.toggle('active',!mode)
    $('objects').setAttribute('aria-pressed',mode)
    $('whole').setAttribute('aria-pressed',!mode)
    if(s.tool!=='move') s.setTool('move')
    else clear()
  }
  const photo=l=>mode&&s.tool==='move'&&l?.asset&&!isObject(l)
  function display(direct,l,ox,oy,z,gesture){
    const show=direct&&s.tool==='move'&&!s.matches,o=s.orbit
    $('props').hidden=!!(s.pick||o||s.matches)
    $('matchBar').inert=$('matchesPanel').inert=!!s.picking
    if(s.matches) $('hint').textContent=s.picking||'Click an object to exclude or restore it'
    $('subjectPane').hidden=!s.pick||!!o
    $('toOriginal').hidden=$('copyToOriginal').hidden=!s.pick||!canCopyBack(s.pick.source)
    $('subjectPane').inert=!!s.picking
    $('posePane').hidden=!o
    $('poseBar').hidden=!o
    $('pickMode').hidden=!show||!!o
    const picture=s.current(),canPick=picture?.asset&&picture.visible&&!picture.locked&&!isObject(picture)
    $('objects').hidden=$('whole').hidden=!canPick||!!s.pick||!!s.picking
    $('finder').hidden=!mode||!canPick||!!s.picking||!!s.pick
    $('chooseMatches').hidden=!(s.pick?.instances.length>1)||!!s.picking
    $('separate').hidden=!!s.pick
    $('people').hidden=!!s.pick
    const bar=$('objectBar')
    bar.hidden=!show||!!o||!!s.picking||!!gesture||!l?.visible||l.locked||!isObject(l)
    if(!show) return
    if(o){
      $('repairPanel').hidden=!s.pick
      $('repairScene').hidden=!!s.pick?.repaired
      $('repairScene').disabled=$('placeObject').disabled=$('rebuild').disabled=!!s.picking
      if(s.pick) $('repairTip').textContent=s.pick.repaired?'Background ready.':s.picking||
        'Place starts the '+repairName()+' repair. You can also prepare it now while you turn the object.'
      $('yaw').value=o.yaw
      $('pitch').value=o.pitch
      $('hint').textContent=(o.mode==='relief'?'Photo relief':'Textured 3D')+' · '+(o.slide?'Drag to position':'Drag to turn · Shift-drag to move')+
        ' · '+Math.round(o.yaw)+'° / '+Math.round(o.pitch)+'°'
      return
    }
    const correction=s.pick?.correction
    if(correction!=null) bar.hidden=true
    $('guide').textContent=s.picking||(correction!=null?(correction?'Click to include':'Click to exclude'):
      s.pick?.repaired?'Background ready · Drag to move':
      s.pick?'Drag to separate · '+repairName()+' repairs the background':
      isObject(l)?'On its own layer · Drag to move':
      canPick?(mode?'Click a person or object':'Drag the entire photo'):
      l?.locked?'Layer locked':l?'Drag to move':'Click a layer or a picture')
    if(bar.hidden) return
    $('liftObject').hidden=!s.pick
    $('turnObject').title=l.pose?'Reopen 3D pose':'Build a relief with the photo on both sides'
    $('turnLabel').textContent=l.pose?'Pose in 3D':'Quick 3D'
    $('turnObject').classList.toggle('primary',!!l.pose)
    $('nativeObject').hidden=!!l.pose
    const matches=s.pick?.instances||[]
    $('nextMatch').hidden=matches.length<2
    if(matches.length>1) $('nextMatch').textContent=(matches.indexOf(s.pick.mask)+1)+' / '+matches.length+' ›'
    const w=$('view').clientWidth,h=$('view').clientHeight
    const b=bounds(l),max=h-bar.offsetHeight-62
    const above=oy+b.top*z-43-bar.offsetHeight,below=oy+b.bottom*z+12
    const min=$('pickMode').offsetTop+$('pickMode').offsetHeight+6
    bar.style.top=clamp(below>max&&above>min?above:below,min,Math.max(min,max))+'px'
    bar.style.left=clamp(ox+b.x*z-bar.offsetWidth/2,6,w-bar.offsetWidth-6)+'px'
  }

  // Keep the repair at the source's depth. Newly lifted objects start in front.
  function layers(subject){
    const out=s.doc.layers.slice()
    if(s.pick){
      const {source,background}=s.pick
      out.splice(out.indexOf(source),1,{...source,visible:false},background)
      if(subject) out.push(subject)
    }else if(s.orbit&&!s.current().pose){
      out.splice(out.indexOf(s.current()),1)
      out.push(subject)
    }else out.splice(out.indexOf(s.current()),1,subject)
    return out
  }
  // Bind the live queue result to this gesture and revision. Esc, switching tools
  // or opening another project detaches the preview without applying a late job.
  async function run(message,work){
    if(s.picking) return
    const token=ticket={}
    s.picking=message
    redraw()
    try{
      return await work(()=>token===ticket)
    }catch(error){
      if(ticket===token) notify(error.message)
    }finally{
      if(ticket===token) waiting=s.picking=null
      redraw()
    }
  }
  async function request(req,current){
    const project=s.id
    const job=await startJob({target:s.current()?.id,...req},null,current)
    if(!job||!current()) return
    const ready=new Promise(done=>waiting={id:job.id,done})
    // Completion can precede the POST response, especially for cached SAM masks.
    const list=await api('projects/'+project+'/jobs')
    if(current()) checkJobs(list)
    return ready
  }
  function complete(job){
    if(waiting?.id!==job.id) return false
    const stale=job.request.revision!==s.revision||s.dirty(true)
    waiting.done(!stale&&job.state==='ready'?job:null)
    waiting=null
    if(job.state==='error') notify(job.message)
    else if(stale) notify('The picture changed. Open Task history in Versions to review this job.')
    return !stale
  }
  async function separate(){
    if(s.doc.layers.length>158) return notify('Make room for two more layers first.')
    await run('Separating subject and background with Ming…',async current=>{
      const job=await request({action:'split',model:'auto',count:2},current)
      if(!job||!current()) return
      const {doc,id}=compose(job)
      await prepare(doc)
      if(current()&&!s.dirty()&&job.request.revision===s.revision) await s.replace(doc,id)
    })
  }
  function select(source,point,refine=false,keyword=''){
    if(s.doc.layers.length>158) return notify('Make room for two more layers first.')
    const points=point?[...(refine?s.pick.points:[]),point]:[]
    if(points.length>64) return notify('Start a new selection to add more points.')
    const prompt=refine?s.pick.keyword||'':keyword||$('findName').value.trim()
    const mask=refine?s.pick.mask:null
    return run('Selecting with SAM 3.1…',async current=>{
      const job=await request({action:'select',individual:true,points,prompt,mask},current)
      if(!job||!current()) return
      $('findName').value=''
      if(!point&&job.result.instances?.length>1) return showMatches(source,job.result,current)
      return pick(source,points,job.result,current,refine)
    })
  }
  async function pick(source,points,{mask,instances=[],keyword,group=false},current,refine=false){
    const pic=await api('pick',{asset:source.asset,mask})
    if(!current()) return
    const part=(name,asset)=>({...source,id:uid(),name,asset,mask:null,pose:null,recipe:null})
    const name=keyword?keyword[0].toUpperCase()+keyword.slice(1,80):'Object'
    const subject=positionFragment(part(name,pic.asset),pic)
    subject.isolated=true
    const backdrop=uid(),background=part('Rebuilt background',backdrop)
    await prepare({layers:[subject,{mask}]})
    if(!current()) return
    const previous=s.pick
    if(previous?.adjusted){
      subject.brightness=previous.subject.brightness
      subject.saturation=previous.subject.saturation
    }
    previewHole(source,mask,backdrop)
    releasePreview([mask,pic.asset])
    s.pick={source,points,mask,instances,keyword,group,subject,background,backdrop,autoRepair:pic.auto_repair,
      initial:{...subject},adjusted:previous?.adjusted}
    if(previous&&previous.source===source&&previous.mask!==mask&&points.length>1) subject.name=previous.subject.name
    const item=previewItem(subject,subject.name)
    $('cutoutThumb').innerHTML=thumbnail(item)
    bindThumbnails($('cutoutThumb'),[item])
    $('subjectName').oninput=e=>{
      subject.name=e.target.value.trim()||'Object'
      Object.assign(item,previewItem(subject,subject.name))
      $('cutoutThumb').querySelector('a').download=item.filename
    }
    $('pickedTitle').textContent='Selected inside photo'
    $('subjectName').value=subject.name
    $('chooseMatches').textContent='Choose from '+instances.length+' objects'
    $('lightObject').value=subject.brightness
    $('colorObject').value=subject.saturation
    if(refine) s.pick.repairOverride=previous?.repairOverride
    showRepairChoice()
    correction(null)
    return s.pick
  }
  async function showMatches(source,{instances,keyword},current,accept){
    const group=await matchContours(source,[...new Set(instances)],current)
    if(!current()||source!==s.current()) return
    const name=s.pick?.subject.name||(keyword?keyword[0].toUpperCase()+keyword.slice(1,120):'Object')
    releasePreview()
    s.pick=null
    s.matches=group
    group.accept=accept
    showRepairChoice()
    $('matchName').value=name
    $('matchBar').hidden=$('matchesPanel').hidden=false
    $('matchLimit').max=group.entries.length
    $('matchesPanel').scrollTop=0
    $('side').classList.remove('open')
    updateMatches()
  }
  function reviewMatches(source,result,accept){
    return run('Tracing objects…',current=>showMatches(source,result,current,accept))
  }
  function updateMatches(){
    const {entries}=s.matches
    const n=entries.filter(item=>item.selected).length
    $('matchCount').textContent=n+' of '+entries.length
    $('matchLimit').value=$('matchTotal').value=n
    $('copyMatches').textContent=n===1?'Copy as layer':'Copy '+n+' as layers'
    $('liftMatches').textContent='Separate '+n+' & repair'
    for(const id of ['copyMatches','liftMatches','useMatches','noMatches']) $(id).disabled=!n
    $('allMatches').disabled=n===entries.length
    redraw()
  }
  function toggleMatch(item){
    item.selected=!item.selected
    updateMatches()
  }
  function setMatchCount(n){
    const {entries}=s.matches
    const delta=n-entries.filter(item=>item.selected).length
    // Reduce from the end without bringing back a manually excluded subject.
    const candidates=entries.filter(item=>item.selected===(delta<0))
    if(delta<0) candidates.reverse()
    for(const entry of candidates.slice(0,Math.abs(delta))) entry.selected=delta>0
    updateMatches()
  }
  async function extractMatches(action){
    const {source,entries,accept}=s.matches
    const masks=[],excluded=[]
    for(const item of entries) (item.selected?masks:excluded).push(item.key)
    const repair=action==='liftMatches',union_only=action==='useMatches'
    const name=$('matchName').value.trim()||'Object'
    if(!union_only&&s.doc.layers.length+masks.length+Number(repair)>160) return notify('Choose fewer objects to stay within 160 layers.')
    await run(union_only?'Combining selection…':'Separating objects…',async current=>{
      const {items,mask,protect}=await api('picks',{asset:source.asset,masks,excluded,union_only})
      if(!current()) return
      if(union_only){
        await prepare({layers:[{mask}]})
        if(!current()) return
        if(accept){
          const doc=structuredClone(s.doc)
          doc.layers.find(l=>l.id===source.id).mask=mask
          return accept({doc,id:source.id})
        }
        source.mask=mask
        s.commit()
        s.setTool('select')
        return
      }
      const doc=structuredClone(s.doc)
      const index=doc.layers.findIndex(l=>l.id===source.id)
      if(index<0) return
      if(repair){
        s.picking='Rebuilding background…'
        redraw()
        const job=await request({action:'erase',target:source.id,mask,protect,model:fillMode()},current)
        if(!job||!current()) return
        doc.layers[index].visible=false
        doc.layers.splice(index+1,0,{...source,id:uid(),name:'Repaired background',asset:job.result.items[0].asset,
          mask:null,pose:null,recipe:job.id,resize_method:''})
      }
      const layers=items.map((pic,i)=>positionFragment({...source,id:uid(),name:name.slice(0,120)+' '+(i+1),
        asset:pic.asset,isolated:true,mask:null,pose:null,recipe:null,resize_method:''},pic))
      doc.layers.push(...layers.reverse())
      await prepare(doc)
      if(!current()) return
      if(accept) return accept({doc,id:doc.layers.at(-1).id})
      await s.replace(doc,doc.layers.at(-1).id)
      s.setTool('move')
      notify(items.length+' separate object layers added')
    })
  }
  function setRepairDefault(value){
    if(s.defaultRepair===value) return
    s.defaultRepair=value
    const selection=s.pick||s.matches
    if(selection&&!selection.repaired&&!selection.repairOverride) showRepairChoice()
  }
  function showRepairChoice(){
    const selection=s.pick||s.matches
    $(s.matches?'copyMatches':'splitObject').before($('repairChoice'))
    $('fillMode').value=selection.repairOverride||s.defaultRepair
    fillTip()
  }
  function fillMode(){
    const value=$('fillMode').value
    return value==='auto'&&(s.matches||s.pick.group||s.pick.instances.length>1)?'turbo':value
  }
  function repairName(){
    const mode=fillMode()
    return (mode==='auto'?s.pick.autoRepair:mode)==='ming'?'Ming':'Qwen'
  }
  function fillTip(){
    const tip=$('fillTip')
    if($('fillMode').value==='ming') tip.textContent='Ming rebuilds the whole background. Other details can change.'
    else if($('fillMode').value==='turbo') tip.textContent='Qwen fills the selected area locally.'
    else if(fillMode()==='turbo') tip.textContent='SAM found several matches. Qwen fills only the selected area.'
    else if(repairName()==='Ming') tip.textContent='This subject covers at least 18% of the photo. Ming rebuilds the background first. Qwen can help if needed.'
    else tip.textContent='This subject covers less than 18% of the photo. Qwen fills the gap.'
    redraw()
  }
  async function repair(erase=false){
    const p=s.pick
    if(p.repaired) return true
    return run(p.moving?'Repairing · Keep dragging or resizing':'Rebuilding background…',async current=>{
      const job=await request({action:erase?'erase':'lift',target:p.source.id,mask:p.mask,model:fillMode()},current)
      if(!job||!current()) return
      const bg={...p.background,asset:job.result.items[0].asset,recipe:job.id,
        name:job.result.repair==='ming'?'Ming background':'Qwen background'}
      await prepare({layers:[bg]})
      if(!current()||s.dirty(true)||job.request.revision!==s.revision) return
      p.background=bg
      p.repaired=true
      return true
    })
  }
  async function lift(subject=s.pick.subject){
    const p=s.pick
    if(p){
      p.moved=true
      p.moving=!!subject&&!s.orbit
      p.erasing=!subject
      const ready=await repair(!subject)
      await finishDrag()
      if(!ready||s.pick!==p){
        if(p===s.pick){
          const {x,y,w,h,rotation}=p.initial
          Object.assign(p.subject,{x,y,w,h,rotation})
          p.moving=p.moved=p.erasing=false
          redraw()
        }
        return false
      }
    }
    const selected=subject||p.background
    s.doc.layers=layers(subject)
    s.selected=selected.id
    clear()
    s.commit()
    return true
  }
  function copy(){
    if(!s.pick) return $('copy').click()
    const {subject}=s.pick
    subject.x+=18
    subject.y+=18
    s.doc.layers.push(subject)
    s.choose(subject.id)
    s.commit()
  }
  function extract(layer,point){
    return run('Selecting with SAM 3.1…',async current=>{
      const job=await request({action:'select',individual:true,source:layer.asset,points:[point]},current)
      if(!job||!current()) return
      const pic=await api('pick',{asset:layer.asset,mask:job.result.mask})
      if(current()) return positionFragment({...layer,asset:pic.asset,isolated:true,pose:null,mask:null},pic)
    })
  }
  function remove(){
    if(s.pick) lift(null)
    else $('remove').click()
  }
  async function edit(tool='edit'){
    if(s.pick?.adjusted&&!await lift()) return
    if(s.pick){
      s.pick.source.mask=s.pick.mask
      s.commit()
    }
    s.setTool(tool)
    if(tool==='edit') $('prompt')?.focus()
  }
  async function reconstruct(template){
    const job=await run('Generating textured 3D…',current=>
      request({action:'object3d',template,mask:s.pick?.mask,points:s.pick?.points||[]},current))
    if(job) await pose(job.result)
  }
  async function openMesh({request:req,result}){
    if(req.project!==s.id||req.revision!==s.revision||s.dirty()) return notify('The picture changed. Reopen this result in a copy.')
    s.setTool('move')
    s.choose(req.target)
    if(req.mask&&!await run('Opening selection…',current=>pick(s.current(),req.points,req,current))) return
    await pose(result)
  }
  async function pose(result){
    if(s.picking) return
    const target=s.pick?.subject||s.current()
    const token=ticket={}
    s.picking='Preparing 3D…'
    redraw()
    try{
      const mode=result?'pbr':target.pose?.mode||'relief'
      const [module,model]=await Promise.all([import('./pose.js'),result||target.pose||api('relief',{asset:target.asset})])
      if(ticket!==token) return
      const {mesh}=model
      const o=await module.createPose(target,mesh,mode,model.front)
      if(ticket!==token){o.dispose();return}
      s.orbit=o
      $('poseTitle').textContent=mode==='pbr'?'Textured 3D':'3D · Photo relief'
      $('poseTip').textContent=mode==='pbr'?'Generated geometry and materials.':'The cutout supplies the texture on both sides. Choose Textured 3D for a full reconstruction.'
      $('glb').onclick=()=>{
        $('glb').href='api/meshes/'+mesh+'/posed?'+new URLSearchParams(meshExport(target,o))
      }
      $('rebuild').hidden=mode==='pbr'
      $('objectSize').value=100
      slide(false)
    }catch(error){
      if(ticket===token) notify(error.message)
    }finally{
      if(ticket===token) s.picking=null
      redraw()
    }
  }
  function slide(value){
    s.orbit.slide=value
    $('orbit').classList.toggle('active',!value)
    $('translate').classList.toggle('active',value)
    redraw()
  }
  function exitPose(){
    waiting?.done()
    ticket=waiting=s.picking=null
    $('poseBar').hidden=true
    $('glb').onclick=null
    s.orbit.dispose()
    s.orbit=null
    $('hint').textContent=''
    redraw()
  }
  // Keep the editor usable during posing. A switch after an adjustment must
  // be deliberate, even when it came from a keyboard shortcut.
  function leavePose(resume){
    if(!s.orbit) return resume()
    if(!s.orbit.changed()){
      exitPose()
      return resume()
    }
    modal('Leave this pose?', '<p>The angle, position or size has changed. Choose Place on the canvas to keep your changes.</p>'+
      '<div class="row settingsActions"><button id="leavePose">Discard and continue</button><button id="stayPose" class="primary">Keep posing</button></div>')
    $('stayPose').onclick=()=>$('modal').close()
    $('leavePose').onclick=()=>{
      $('modal').close()
      exitPose()
      resume()
    }
  }
  document.addEventListener('click',e=>{
    if(!s.orbit) return
    const el=e.target.closest('button,.layer')
    if(!el?.matches('#home,#files,#documents button,#actions button:not(#export),#rail button,#stack button:not(#closeSide),.layer,.layer button,#size')) return
    e.stopPropagation()
    e.preventDefault()
    leavePose(()=>el.click())
  },true)
  function key(e,k,resume){
    if(k==='escape'&&(s.pick||s.picking||s.orbit||s.matches)){
      if(s.orbit) exitPose()
      else clear()
      return true
    }
    if(s.orbit){
      if(k==='0') return false
      if((e.ctrlKey||e.metaKey)&&k==='s') return false
      if(['o','v','a','b','e','t','i','delete','backspace'].includes(k)||(e.ctrlKey||e.metaKey)&&['d','z','y'].includes(k)){
        e.preventDefault()
        leavePose(resume)
      }
      return true
    }
    if(s.picking||s.matches&&k!=='0'){
      if((e.ctrlKey||e.metaKey)&&['d','s'].includes(k)) e.preventDefault()
      return true
    }
    if(s.preview) return false
    if(!e.ctrlKey&&!e.metaKey&&['o','v'].includes(k)){
      pointer(k==='o')
      return true
    }
    if(!s.pick) return false
    if((e.ctrlKey||e.metaKey)&&k==='d'){e.preventDefault();copy();return true}
    if(k==='delete'||k==='backspace'){remove();return true}
    if(k==='i'){edit();return true}
    const step={arrowup:[0,-1],arrowdown:[0,1],arrowleft:[-1,0],arrowright:[1,0]}[k]
    if(step){
      e.preventDefault()
      s.pick.subject.x+=step[0]*(e.shiftKey?10:1)
      s.pick.subject.y+=step[1]*(e.shiftKey?10:1)
      lift()
      return true
    }
    return false
  }
  function correction(value){
    s.pick.correction=value
    $('include').setAttribute('aria-pressed',String(value===1))
    $('exclude').setAttribute('aria-pressed',String(value===0))
    $('side').classList.remove('open')
    redraw()
  }
  $('include').onclick=()=>correction(s.pick.correction===1?null:1)
  $('exclude').onclick=()=>correction(s.pick.correction===0?null:0)
  for(const [id,prop] of [['lightObject','brightness'],['colorObject','saturation']]){
    $(id).oninput=e=>{
      s.pick.subject[prop]=Number(e.target.value)
      s.pick.adjusted=true
      redraw()
    }
  }
  $('yaw').oninput=e=>s.orbit.turn(Number(e.target.value),s.orbit.pitch)
  $('pitch').oninput=e=>s.orbit.turn(s.orbit.yaw,Number(e.target.value))
  $('objects').onclick=()=>pointer(true)
  $('whole').onclick=()=>pointer(false)
  $('splitObject').onclick=$('liftObject').onclick=()=>lift()
  $('cloneObject').onclick=copy
  $('toOriginal').onclick=$('copyToOriginal').onclick=()=>copyBack(s.pick.source,s.pick.subject)
  $('dropObject').onclick=remove
  $('editObject').onclick=()=>edit()
  $('dismissObject').onclick=()=>s.pick?clear():s.choose(null)
  $('finder').onsubmit=e=>{
    e.preventDefault()
    const name=$('findName').value.trim()
    if(!name) return $('findName').focus()
    $('findName').blur()
    select(s.current(),null,false,name)
  }
  $('people').onclick=()=>select(s.current(),null,false,'person')
  $('chooseMatches').onclick=()=>reviewMatches(s.pick.source,s.pick)
  $('matchLimit').oninput=e=>setMatchCount(e.target.valueAsNumber)
  $('allMatches').onclick=()=>setMatchCount(s.matches.entries.length)
  $('noMatches').onclick=()=>setMatchCount(0)
  $('cancelMatches').onclick=clear
  for(const id of ['copyMatches','liftMatches','useMatches']) $(id).onclick=()=>extractMatches(id)
  $('separate').onclick=separate
  $('fillMode').onchange=e=>{
    const selection=s.pick||s.matches
    selection.repairOverride=e.target.value
    fillTip()
  }
  $('nextMatch').onclick=()=>{
    const p=s.pick,matches=p.instances
    const mask=matches[(matches.indexOf(p.mask)+1)%matches.length]
    run('Selecting subject…',current=>pick(p.source,[],{...p,mask},current))
  }
  $('turnObject').onclick=()=>pose()
  $('cancelPose').onclick=exitPose
  $('front').onclick=()=>s.orbit.turn(0,0)
  $('objectSize').oninput=e=>s.orbit.resize(Number(e.target.value)/100)
  $('orbit').onclick=()=>slide(false)
  $('translate').onclick=()=>slide(true)
  $('repairScene').onclick=()=>repair()
  $('placeObject').onclick=async()=>{
    const o=s.orbit
    $('posePane').inert=$('poseBar').inert=true
    try{
      const placed=await o.capture()
      if(o!==s.orbit) return
      if(placed===s.current()) exitPose()
      else await lift(placed)
    }finally{$('posePane').inert=$('poseBar').inert=false}
  }
  $('nativeObject').onclick=$('rebuild').onclick=async()=>{
    modal('3D with textures','<p>Reconstruct this cutout as a textured object you can turn and place.</p>'+picker+
      '<p>Auto uses FLiTo native PBR for non-commercial research. Fine details may change.'+(s.orbit?' The current preview pose will reset.':'')+'</p><button class="primary full" id="start3d" disabled>Generate textured 3D</button>')
    const start=$('start3d')
    await setTemplate('object3d')
    if(!start.isConnected) return
    start.disabled=false
    $('start3d').onclick=()=>{
      const template=$('template').value
      $('modal').close()
      if(s.orbit) exitPose()
      reconstruct(template)
    }
  }
  return {clear,display,photo,layers,lift,key,select,complete,openMesh,pointer,edit,extract,reviewMatches,toggleMatch,setRepairDefault}
}
