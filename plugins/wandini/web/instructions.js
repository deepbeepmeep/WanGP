// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,esc,icon,modal,notify} from './ui.js'

// Only save the words. Loading one never changes the mode, permissions,
// image references or selected layer, and never starts a job.
const storage='wangp.wandini.instructions'
const label=(classic,magic)=>document.documentElement.classList.contains('magic')?magic:classic
function library(){
  const entries=JSON.parse(localStorage.getItem(storage)||'[]')
  return entries.filter(item=>typeof item?.name==='string'&&typeof item.text==='string')
}
function save(entries){
  localStorage.setItem(storage,JSON.stringify(entries))
  $('modal').close()
}

export function instructionField(){
  return '<label><span class="magicOnly">Spell · </span>Instruction'+
    '<textarea id="prompt" rows="4" maxlength="3000" placeholder="Warm the scene and add a white SUMMIT title at the top."></textarea></label>'+
    '<div class="row instructions">'+
    '<button id="openInstructions" title="Browse saved instructions">'+icon('book')+
    '<span class="magicOnly">Spellbook</span><span class="classicOnly">Saved instructions</span></button>'+
    '<button id="saveInstruction" title="Save this instruction in this browser"><span>Save<span class="magicOnly"> spell</span></span></button></div>'
}

export function bindInstructions(){
  const prompt=$('prompt')
  $('saveInstruction').onclick=()=>{
    const text=prompt.value.trim()
    if(!text){prompt.focus();return notify('Write an instruction first.')}
    const entries=library()
    modal(label('Save instruction','Save spell'),'<label>Name<input id="instructionName" class="full" maxlength="80"></label>'+
      '<p>Only the instruction is saved in this browser. You can use it with any image.</p>'+
      '<button class="primary full" id="storeInstruction"></button>')
    const name=$('instructionName'),store=$('storeInstruction')
    name.value=entries.find(item=>item.text===text)?.name||text.split('\n')[0].slice(0,60)
    name.oninput=()=>{
      store.disabled=!name.value.trim()
      store.textContent=entries.some(item=>item.name===name.value.trim())?label('Replace existing instruction','Replace existing spell'):'Save'
    }
    name.oninput()
    name.focus()
    name.select()
    store.onclick=()=>{
      const title=name.value.trim()
      save([{name:title,text},...entries.filter(item=>item.name!==title)])
      notify(label('Instruction saved.','Spell saved.'))
    }
  }
  $('openInstructions').onclick=()=>$('spellbook').click()
}

export function instructionBook(s){
  const banner=$('queuedInstruction')
  let queued
  function clear(){
    queued=null
    banner.hidden=true
  }
  banner.querySelector('button').onclick=clear
  function use(entry){
    if(!s.id){
      queued=entry
      banner.querySelector('.grow').textContent='Open an image to use “'+entry.name+'” in Deepy.'
      banner.hidden=false
      return
    }
    if(s.preview||s.orbit||s.pick||s.picking||s.matches) return notify('Finish the current action before opening Deepy.')
    if(s.tool!=='plan'||!$('openInstructions')) s.setTool('plan')
    const prompt=$('prompt')
    if(prompt.readOnly) return notify('Wait for the current task to finish.')
    if(entry){
      prompt.value=entry.text
      prompt.dispatchEvent(new Event('input',{bubbles:true}))
    }
    prompt.focus()
  }
  $('spellbook').onclick=()=>{
    const entries=library()
    const intro=entries.length?(s.id?'Choose an instruction to load it into Deepy. Review it before running.':
      'Choose an instruction, then open an image to review it in Deepy.'):
      (s.id?'':'Open an image first. ')+'Write an instruction in Deepy and choose '+label('Save','Save spell')+' to use it again with any image.'
    modal(label('Saved instructions','Spellbook · Saved instructions'),
      '<p>'+intro+'</p><section id="instructionList"></section>'+
      (!entries.length&&s.id?'<button class="primary" id="newInstruction">'+label('Open Deepy','Write a spell in Deepy')+'</button>':''))
    if($('newInstruction')) $('newInstruction').onclick=()=>{$('modal').close();use()}
    for(const entry of entries){
      const row=document.createElement('div')
      row.className='row'
      row.innerHTML='<button class="grow record"><b>'+esc(entry.name)+'</b><small>'+esc(entry.text)+'</small></button>'+
        '<button aria-label="Remove '+esc(entry.name)+'" title="Remove from saved instructions">'+icon('trash')+'</button>'
      row.firstElementChild.onclick=()=>{$('modal').close();use(entry)}
      const remove=row.lastElementChild
      remove.onclick=()=>{
        remove.textContent='Remove?'
        remove.onclick=()=>{
          save(entries.filter(item=>item!==entry))
          if(queued?.name===entry.name) clear()
          notify(label('Instruction removed.','Spell removed.'))
        }
      }
      $('instructionList').append(row)
    }
  }
  return ()=>{
    if(!queued) return
    use(queued)
    clear()
  }
}
