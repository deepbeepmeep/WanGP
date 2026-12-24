// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,api,modal,choices,notify} from './ui.js'

const labels={edit:'Edit and Place',generate:'Create',object3d:'3D with textures',video:'Image to video',upscale:'Image upsampling',resize:'While enlarging objects and layers'}
const key='wangp.wandini.templates'
const languageKey='wangp.wandini.terminology'
function terminology(){
  try{return localStorage.getItem(languageKey)||'auto'}catch{return 'auto'}
}
function magicEnabled(choice,christmas='december'){
  return choice==='magic'||choice==='auto'&&(christmas==='always'||christmas==='december'&&new Date().getMonth()===11)
}
export function applyTerminology(christmas){
  const magic=magicEnabled(terminology(),christmas)
  document.documentElement.classList.toggle('magic',magic)
  $('spellbook').title=magic?'Spellbook · Saved Deepy instructions':'Saved Deepy instructions'
  $('spellbook').setAttribute('aria-label',magic?'Spellbook':'Saved instructions')
}
const roleOf=action=>({mesh:'object3d',pin:'edit'}[action]||action)
export function preferences(){
  try{return JSON.parse(localStorage.getItem(key))||{}}catch{return {}}
}
export function resizeMethod(){
  return preferences().resize||'kandinsky_imagesr_flash*2'
}
function populate(select,role,group){
  const saved=preferences()[role]||''
  const auto=group.choices.find(c=>c.name===group.auto)
  // The tool has its own multiplier. Keep scale-specific defaults in Settings.
  if(role==='upscale'&&select.id==='template'){
    const groups=new Map()
    for(const choice of group.choices){
      if(!groups.has(choice.method)) groups.set(choice.method,[])
      groups.get(choice.method).push(choice)
    }
    const label=item=>item.label.replace(/ x[\d.]+$/i,'')
    select.replaceChildren()
    function option(item,title,value){
      const el=new Option(title,value)
      el.dataset.scale=item.scale
      el.dataset.scales=groups.get(item.method).map(c=>c.scale).sort((a,b)=>a-b).join(',')
      select.add(el)
    }
    if(auto) option(auto,'Auto · '+label(auto),'')
    for(const list of groups.values()){
      const item=list.find(c=>c.name===saved)||list[0]
      option(item,label(item),item.name)
    }
    if(saved&&!group.choices.some(item=>item.name===saved)) select.add(new Option('Unavailable · choose another option',saved))
    select.value=saved
    select.disabled=false
    return
  }
  const names=Object.fromEntries(group.choices.map(c=>[c.name,c.label]))
  if(saved&&!(saved in names)) names[saved]='Unavailable · choose another option'
  select.innerHTML=choices({'':'Auto · '+(auto?.label||group.auto),...names},saved)
  for(const [i,item] of group.choices.entries()) if(item.scale) select.options[i+1].dataset.scale=item.scale
  if(auto?.scale) select.options[0].dataset.scale=auto.scale
  select.disabled=false
}

export async function openSettings(s){
  modal('WanDini settings','<label>Terminology<select id="terminology">'+
    choices({auto:'Auto · Follow WanGP Christmas decorations',magic:'Magic · All year',classic:'Classic · All year'},terminology())+'</select></label>'+
    '<p id="termHint"></p>'+
    '<label>Default repair model<select id="defaultRepair" disabled>'+
    choices({auto:'Automatic',ming:'Ming',turbo:'Qwen'})+'</select></label>'+
    '<p>Saved in WanGP for all images. Automatic chooses between Ming and Qwen. You can override Repair for one selection.</p>'+
    '<h3>Browser defaults</h3><div id="modelDefaults">'+
    Object.entries(labels).map(([role,label])=>'<label>'+label+'<select data-role="'+role+'" disabled><option>Loading…</option></select></label>').join('')+
    '</div><p>Resizing starts a background task when you exceed the source pixels. WanDini reuses each 2× result.</p>'+
    '<p class="warn" role="alert" id="settingsError"></p>'+
    '<div class="row settingsActions"><button id="defaults" disabled>Reset to Auto</button><button class="primary" id="saveDefaults" disabled>Save</button></div>')
  const save=$('saveDefaults'),reset=$('defaults'),repair=$('defaultRepair'),error=$('settingsError')
  const terms=$('terminology')
  let catalog,saved
  terms.onchange=()=>{
    const magic=magicEnabled(terms.value,saved?.christmas)
    $('termHint').textContent=(terms.value==='auto'?(magic?'Magic':'Classic')+' is active now. ':'')+
      (magic?'Look for Spellbook in the top bar, Wand in the toolbar and Cast in Deepy.':
       'Use Saved instructions in the top bar, Pointer in the toolbar and Execute in Deepy.')+' Saved in this browser.'
  }
  const inputs=[...$('modal').querySelectorAll('[data-role]')]
  try{
    saved=await api('preferences')
  }catch(e){error.textContent=e.message;return}
  if(!save.isConnected) return
  terms.onchange()
  repair.value=saved.repair
  // A slow or unavailable model catalog shouldn't block language or repair settings.
  api('templates').then(data=>{
    if(!save.isConnected) return
    for(const el of inputs) populate(el,el.dataset.role,data[el.dataset.role])
    catalog=data
    reset.disabled=false
  }).catch(e=>{error.textContent='Model choices unavailable. '+e.message})
  reset.onclick=()=>{
    terms.value='auto'
    terms.onchange()
    repair.value='auto'
    inputs.forEach(el=>el.value='')
  }
  save.disabled=repair.disabled=false
  save.onclick=async()=>{
    save.disabled=reset.disabled=repair.disabled=true
    try{
      if(repair.value!==saved.repair){
        const updated=await api('preferences',{repair:repair.value})
        s.objects.setRepairDefault(updated.repair)
      }
      if(catalog) localStorage.setItem(key,JSON.stringify(Object.fromEntries(inputs.map(el=>[el.dataset.role,el.value]))))
      localStorage.setItem(languageKey,terms.value)
      applyTerminology(saved.christmas)
    }catch(e){
      error.textContent=e.message
      save.disabled=repair.disabled=false
      reset.disabled=!catalog
      return
    }
    if(!save.isConnected) return
    $('modal').close()
    const active=$('tools').querySelector('#template')
    if(active&&catalog) setTemplate(active.dataset.task,catalog)
    notify('WanDini settings saved.')
  }
}

export const picker='<label id="templateField"><span></span><select id="template" disabled></select></label>'
export async function setTemplate(action,catalog){
  const el=$('template'),role=roleOf(action)
  el.dataset.task=action
  $('templateField').hidden=!labels[role]
  el.disabled=true
  el.replaceChildren()
  el.onchange=null
  if(!labels[role]) return
  el.previousElementSibling.textContent=role==='upscale'?'Image upsampler':'Deepy template'
  el.innerHTML='<option>Loading…</option>'
  const data=catalog||await api('templates')
  if(!el.isConnected||el.dataset.task!==action) return
  populate(el,role,data[role])
  el.dispatchEvent(new Event('change'))
}
