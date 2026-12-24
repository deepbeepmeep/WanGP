// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,icon,choices,notify} from './ui.js'
import {redraw} from './canvas.js'

const names={select:'Select',edit:'Edit',split:'Split'}
export function remaining(doc,plan){
  return plan.result.changes.length-(doc.suggestions?.[plan.id]?.applied.length||0)
}

// Save accepted steps in the same undo entry as the pixels or layer edits.
// A model edit replaces the old layer, while a split offers several new targets.
export function markApplied(doc,plan,indices,target,replacements){
  doc.suggestions??={}
  const progress=doc.suggestions[plan.id]??={applied:[],targets:{}}
  for(const index of indices){
    if(progress.applied.includes(index)) throw Error('This suggestion has already been applied.')
    progress.applied.push(index)
    if(replacements?.length){
      const original=plan.result.changes[index].id
      // Editing one part of a split should leave the other parts available.
      const others=(progress.targets[original]||[]).filter(id=>id!==target)
      progress.targets[original]=[...replacements,...others]
    }
  }
}

function describe(doc,change,progress){
  const original=change.id
  const ids=progress?.targets[original]||[original]
  const targets=ids.map(id=>doc.layers.find(l=>l.id===id)).filter(Boolean)
  const target=targets.find(l=>l.visible&&!l.locked)||targets.find(l=>!l.locked)||targets[0]
  const issue=!original?'':!target?'Layer removed':target.locked?'Unlock this layer first':
    change.action&&!target.visible?'Show this layer first':''
  const details=Object.entries(change).filter(([k])=>!['id','layer','name','action'].includes(k))
    .map(([k,v])=>k==='prompt'?v:k+' '+v).join(' · ')
  const label=change.action?names[change.action]:targets.length>1?'Layer':target?.name||'New text'
  return {change:{...change,id:target?.id},targets,issue,details:label+' · '+details}
}

export function suggestions(s,plan,{compose,openTool,keep,recover,back,focus,checked,targets}){
  const {request,result}=plan,base=s.doc
  const progress=base.suggestions?.[plan.id]
  const applied=progress?.applied||[]
  const rows=result.changes.map(c=>describe(base,c,progress))
  if(targets) rows.forEach((row,i)=>{row.change.id=targets[i]})
  const pending=rows.map((_,i)=>i).filter(i=>!applied.includes(i)&&!rows[i].issue)
  const stale=!progress&&request.revision!==s.revision
  const initial=checked??[pending.includes(focus)?focus:pending[0]]
  const tools=$('tools')
  s.setTool('preview',true)
  $('status').hidden=true
  let html='<div class="row"><h2 class="grow">Suggestions</h2><button id="closeTool" title="Close suggestions">'+icon('close')+'</button></div>'+
    '<div class="row suggestionNav"><span class="grow">'+applied.length+' of '+rows.length+' applied</span>'+
    '<button id="prevStep" title="Previous suggestion (←)" aria-label="Previous suggestion">‹ Prev</button>'+
    '<button id="nextStep" title="Next suggestion (→)" aria-label="Next suggestion">Next ›</button></div>'
  if(request.prompt) html+='<details><summary>Original request</summary><p>'+esc(request.prompt)+'</p></details>'
  if(stale) html+='<p class="warn">This list is from an earlier version. Check the preview and targets before applying a step here.</p>'
  html+='<div id="suggestionList">'
  rows.forEach(({change,targets,issue,details},i)=>{
    const done=applied.includes(i)
    html+='<div class="suggestion'+(done?' done':'')+'"><label class="row">'+
      '<input type="checkbox" data-change="'+i+'" '+(done||initial.includes(i)&&!issue?'checked ':'')+(done||issue?'disabled':'')+'>'+
      '<span class="grow">'+esc(change.name)+'<small>'+esc(done?'Applied':issue||details)+'</small></span></label>'
    if(!done&&!issue&&targets.length>1){
      html+='<select aria-label="Target for '+esc(change.name)+'" data-target="'+i+'">'+
        choices(Object.fromEntries(targets.filter(l=>!l.locked&&(!change.action||l.visible)).map(l=>[l.id,l.name])),change.id)+'</select>'
    }
    html+='</div>'
  })
  html+='</div><div class="suggestionFooter"><button class="primary full" id="apply"></button>'+
    '<div class="row wrap"><button class="box" id="dismiss">'+(pending.length?'Close':'Done')+'</button>'+
    (back?'<button id="back">Task history</button>':'')+
    (stale&&plan.canFork?'<button id="recover">Review in a copy</button>':'')+'</div></div>'
  tools.innerHTML=html
  const apply=$('apply'),boxes=[...tools.querySelectorAll('[data-change]')]
  const selected=()=>pending.filter(i=>boxes[i].checked)
  const selectedChanges=()=>selected().map(i=>rows[i].change)
  const preview=()=>{
    const changes=selectedChanges(),action=changes[0]?.action
    apply.hidden=!pending.length
    apply.disabled=!changes.length
    apply.textContent=action?'Open '+names[action]:changes.length===1?'Apply suggestion':'Apply checked steps'
    const {doc,id}=compose(plan,changes,base)
    s.preview=doc
    s.previewMask=doc.layers.find(l=>l.id===id)?.mask?id:null
    $('compare').disabled=false
    redraw()
    s.resumePreview=()=>suggestions(s,plan,{compose,openTool,keep,recover,back,checked:selected(),targets:rows.map(r=>r.change.id)})
  }
  for(const i of pending){
    boxes[i].onchange=()=>{
      // One model prompt at a time. Local edits can still be previewed and kept together.
      if(boxes[i].checked) for(const j of pending){
        if(i!==j&&(rows[i].change.action||rows[j].change.action)) boxes[j].checked=false
      }
      preview()
    }
  }
  for(const el of tools.querySelectorAll('[data-target]')) el.onchange=()=>{
    rows[el.dataset.target].change.id=el.value
    preview()
  }
  function show(i){
    for(const j of pending) boxes[j].checked=i===j
    boxes[i].scrollIntoView({block:'nearest'})
    preview()
  }
  s.browse=delta=>{
    if(!pending.length) return
    const list=selected()
    const pos=list.length===1?pending.indexOf(list[0]):delta>0?-1:0
    show(pending[(pos+delta+pending.length)%pending.length])
  }
  $('prevStep').disabled=$('nextStep').disabled=pending.length<2
  $('prevStep').onclick=()=>s.browse(-1)
  $('nextStep').onclick=()=>s.browse(1)
  $('closeTool').onclick=$('dismiss').onclick=()=>s.setTool('move',true)
  if($('back')) $('back').onclick=()=>s.setTool(back)
  if($('recover')) $('recover').onclick=recover
  apply.onclick=async()=>{
    if(s.doc!==base||s.id!==request.project||s.dirty()) return notify('Finish saving before applying a suggestion.')
    const list=selected(),changes=selectedChanges()
    if(changes[0].action) return openTool(plan,list[0],changes[0])
    tools.inert=true
    try{await keep(plan,list,compose(plan,changes,base))}
    finally{tools.inert=false}
  }
  if(selected().length===1) show(selected()[0])
  else preview()
}
