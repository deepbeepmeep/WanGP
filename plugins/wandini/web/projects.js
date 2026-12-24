// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,uid,api,request,icon,modal,notify} from './ui.js'
import {busy,positionFragment} from './canvas.js'

const nameOf=r=>r.title||'Untitled'
const entry=r=>icon('layers')+'<span>'+esc(nameOf(r))+'</span><small>'+r.count+(r.count===1?' layer · ':' layers · ')+new Date(r.updated).toLocaleDateString()+'</small>'

// Keep document histories in memory. Persist just the tab order and active ID.
// Inactive tabs do not hold decoded images, 3D scenes or event streams.
export function projectTabs(s,home){
  const tabs=new Map()
  let saving=Promise.resolve(),opening=false,deleting
  function render(persist=true){
    $('documents').hidden=!tabs.size
    $('openMore').hidden=!s.id
    $('cloneProject').hidden=$('deleteProject').hidden=!s.id
    $('tabs').replaceChildren(...Array.from(tabs,([id,r])=>{
      const el=document.createElement('div')
      el.className='docTab'+(id===s.id?' active':'')
      el.dataset.project=id
      const title=esc(nameOf(r))
      el.innerHTML='<button title="'+title+'" aria-pressed="'+(s.id===id)+'">'+icon('image')+'<span class="ellipsis">'+title+'</span></button>'+
        '<button title="Close tab" aria-label="Close '+title+'">'+icon('close')+'</button>'
      el.firstChild.onclick=()=>activate(id)
      el.lastChild.onclick=()=>close(id)
      return el
    }))
    $('tabs').querySelector('.active')?.scrollIntoView({block:'nearest',inline:'nearest'})
    if(!persist) return
    const state={images:[...tabs.keys()],active:s.id}
    saving=saving.then(()=>api('tabs',state)).catch(e=>notify(e.message))
  }
  function register(record){
    tabs.set(record.id,{title:record.doc.title})
  }
  async function restore(){
    const saved=await api('tabs')
    for(const r of saved.images) tabs.set(r.id,{title:r.title})
    render(false)
    return tabs.has(saved.active)?saved.active:null
  }
  async function activate(id){
    if(opening||id===s.id) return
    opening=true
    try{
      if(s.doc) await s.save()
      const record=await api('projects/'+id)
      await s.open(record,true)
      return true
    }catch(error){
      if(error.status===400){
        tabs.delete(id)
        render()
        if(!s.id) await home()
      }
      throw error
    }finally{opening=false}
  }
  async function close(id,deleted=false){
    if(opening) return
    if(id===s.id){
      const ids=[...tabs.keys()],index=ids.indexOf(id)
      const next=ids[index+1]||ids[index-1]
      if(!deleted) await s.save()
      if(next){
        try{await s.open(await api('projects/'+next),true)}
        catch(error){
          if(error.status!==400) throw error
          tabs.delete(next)
          await home()
        }
      }else await home()
    }
    tabs.delete(id)
    render()
  }
  async function duplicate(id){
    if(s.id) await s.save()
    const {doc}=await api('projects/'+id)
    const used=new Set((await api('projects')).map(p=>p.title))
    const base=(doc.title||'Untitled').slice(0,86)+' copy'
    doc.title=base
    for(let i=2;used.has(doc.title);i++) doc.title=base+' ('+i+')'
    for(const l of doc.layers) l.recipe=null
    await s.open(await api('projects',{doc}))
  }
  async function remove(r){
    if(s.id===r.id){
      await s.save()
      r={id:s.id,title:s.doc.title,revision:s.revision}
    }
    modal('Delete image?', '<p>Move <b>'+esc(nameOf(r))+'</b>, its layers, versions and WanGP workspace with all its media to the trash? Other projects and exports saved elsewhere will stay intact.</p>'+
      '<p class="warn" id="deleteError"></p><div class="row settingsActions"><button id="cancelDelete" class="box">Cancel</button><button id="confirmDelete">Delete image and workspace</button></div>')
    $('cancelDelete').onclick=()=>$('modal').close()
    $('cancelDelete').focus()
    $('confirmDelete').onclick=async e=>{
      const button=e.currentTarget
      button.disabled=true
      deleting=r.id
      try{
        await request('projects/'+r.id+'?revision='+r.revision,{method:'DELETE'})
        $('modal').close()
        sessionStorage.removeItem('wangp.wandini.'+r.id)
        await close(r.id,true)
        if(!s.id) await recent()
        notify('Image and workspace moved to trash')
      }catch(error){
        if(button.isConnected&&$('modal').open){
          $('deleteError').textContent=error.message
          button.disabled=false
        }else notify(error.message)
      }finally{deleting=null}
    }
  }
  async function recent(lastOpened){
    const records=await api('projects')
    if(s.id) return
    const index=records.findIndex(r=>r.id===lastOpened)
    if(index>0) records.unshift(...records.splice(index,1))
    $('recent').innerHTML=records.length?'<h2>Recent projects</h2>':''
    for(const r of records){
      const row=document.createElement('div')
      row.className='projectRow'
      row.innerHTML='<button class="record">'+entry(r)+'</button>'+
        '<button title="Duplicate image with all layers" aria-label="Duplicate image">'+icon('copy')+'</button>'+
        '<button class="danger" title="Delete image" aria-label="Delete image">'+icon('trash')+'</button>'
      if(r.id===lastOpened) row.querySelector('small').prepend('Last opened · ')
      row.firstChild.onclick=()=>activate(r.id)
      row.children[1].onclick=()=>duplicate(r.id)
      row.lastChild.onclick=()=>remove(r)
      $('recent').append(row)
    }
  }
  function selected(){
    const l=s.pick?.subject||s.current()
    if(!l||s.preview||s.orbit||s.picking||busy()) return
    return structuredClone(l)
  }
  async function paste(source){
    if(!s.doc||s.preview||s.orbit||s.picking||busy()) return notify('Finish the current action before pasting.')
    const doc=s.doc
    let l={...source,id:uid(),visible:true,locked:false,group:null,recipe:null}
    if(l.mask&&l.asset){
      const cut=await api('pick',{asset:l.asset,mask:l.mask})
      l=positionFragment({...l,asset:cut.asset,isolated:true,mask:null,pose:null,resize_method:''},cut)
    }
    if(s.doc!==doc) return
    const a=l.rotation*Math.PI/180,c=Math.abs(Math.cos(a)),sn=Math.abs(Math.sin(a))
    const scale=Math.min(1,doc.width/(l.w*c+l.h*sn),doc.height/(l.w*sn+l.h*c))
    Object.assign(l,{x:doc.width/2,y:doc.height/2,w:l.w*scale,h:l.h*scale})
    s.setTool('move')
    await s.add(l)
    notify('Copied '+(l.name||'layer')+' · Drag to move')
  }
  async function copyTo(){
    const source=selected()
    if(!source) return
    const records=(await api('projects')).filter(r=>r.id!==s.id)
    modal('Copy to another image','<p>Copy <b>'+esc(source.name)+'</b> as a new top layer.</p><div id="targets"></div>'+
      '<button class="box full" id="copyNew">'+icon('add')+'New blank image</button>')
    for(const opened of [true,false]){
      const group=records.filter(r=>tabs.has(r.id)===opened)
      if(!group.length) continue
      $('targets').insertAdjacentHTML('beforeend','<h3>'+(opened?'Open images':'Recent projects')+'</h3>')
      for(const r of group){
        const button=document.createElement('button')
        button.className='record'
        button.innerHTML=entry(r)
        button.onclick=async()=>{
          if(await activate(r.id)) await paste(source)
        }
        $('targets').append(button)
      }
    }
    $('copyNew').onclick=async()=>{
      await s.save()
      const {width,height}=s.doc
      await s.open(await api('projects',{doc:{title:source.name.slice(0,100)||'Untitled',width,height,layers:[]}}))
      await paste(source)
    }
  }
  // The token refers only to the layer copied in this editor. An external
  // image paste continues to use the normal file import path.
  let clipboard
  const mime='application/x-wangp-layer'
  document.addEventListener('copy',e=>{
    if($('modal').open||e.target.matches('input:not([type=checkbox]),textarea,select')||!getSelection().isCollapsed) return
    const source=selected()
    if(!source) return
    clipboard={key:uid(),source}
    e.clipboardData.setData(mime,clipboard.key)
    e.clipboardData.setData('text/plain',source.name)
    e.preventDefault()
    notify('Layer copied · Switch images and press Ctrl V')
  })
  document.addEventListener('paste',e=>{
    if(!clipboard||$('modal').open||e.target.matches('input,textarea,select')||e.clipboardData.getData(mime)!==clipboard.key) return
    e.preventDefault()
    paste(clipboard.source)
  })
  $('openMore').onclick=home
  $('cloneProject').onclick=()=>duplicate(s.id)
  $('deleteProject').onclick=()=>remove({id:s.id})
  $('copyTo').onclick=copyTo
  return {tabs,register,activate,render,restore,recent,copyTo,close,deleting:id=>id===deleting}
}
