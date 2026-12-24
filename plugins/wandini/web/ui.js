// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
export const $ = id => document.getElementById(id)
export const uid = () => [...crypto.getRandomValues(new Uint8Array(16))].map(n=>n.toString(16).padStart(2,'0')).join('')
export const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const clamp = (n,low,high) => Math.min(high,Math.max(low,n))
export const makeCanvas = (w,h) => Object.assign(document.createElement('canvas'),{width:w,height:h})
let encoder
const encodings=new Map()
export async function blob(c){
  if(typeof OffscreenCanvas==='undefined'||!OffscreenCanvas.prototype.convertToBlob){
    return new Promise((ok,fail)=>c.toBlob(b=>b?ok(b):fail(Error('Could not render at this size.')),'image/png'))
  }
  if(!encoder){
    encoder=new Worker(new URL('./encode.js',import.meta.url))
    encoder.onmessage=({data:{id,blob,error}})=>{
      const {resolve,reject}=encodings.get(id)
      encodings.delete(id)
      if(error) reject(Error(error))
      else resolve(blob)
    }
    encoder.onerror=()=>{
      for(const task of encodings.values()) task.reject(Error('PNG encoding failed.'))
      encodings.clear()
      encoder.terminate()
      encoder=null
    }
  }
  const bitmap=await createImageBitmap(c)
  const id=uid()
  return new Promise((resolve,reject)=>{
    encoder.postMessage({id,bitmap},[bitmap])
    encodings.set(id,{resolve,reject})
  })
}
export const download = (url,name) => {
  const a=Object.assign(document.createElement('a'),{href:url,download:name})
  a.click()
}
const paths = {
 pan:'M7 12V5a1.6 1.6 0 0 1 3.2 0v5-7a1.6 1.6 0 0 1 3.2 0v7-5a1.6 1.6 0 0 1 3.2 0v6-3a1.6 1.6 0 0 1 3.2 0v6c0 5-2.6 8-7 8-3 0-5-1.6-6.8-4l-3.5-5a1.7 1.7 0 0 1 2.5-2.2l2 1.2Z',
 rotate:'M20 11a8 8 0 1 0-2 6M20 4v7h-7',
 settings:'M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M11 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0m6 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0m-6 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
 upscale:'M14 3h7v7m0-7-8 8M3 14v7h7m-7 0 8-8M3 9V3h6m12 12v6h-6',
 book:'M12 6Q7 3 2 5v15q5-2 10 1 5-3 10-1V5q-5-2-10 1v15M5 9h4M5 12h3M17 8v6m-3-3h6',
 layers:'M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
 image:'M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M16 8h.1',
 folder:'M2 6V4h7l3 3h10v13H2zM2 10h20',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 add:'M12 5v14M5 12h14',minus:'M5 12h14',close:'M6 6l12 12M6 18 18 6',
 undo:'M9 5l-6 6 6 6M3 11h11a6 6 0 0 1 6 6v2',
 redo:'M15 5l6 6-6 6M21 11H10a6 6 0 0 0-6 6v2',
 history:'M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v5l3 2',
 tray:'M2 14l4-10h12l4 10v6H2zM2 14h6l2 3h4l2-3h6',
 download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2l-2 2v1M12 17h.1',
 compare:'M12 2v20M9 5H3v14h6m6-14h6v14h-6',
 up:'M6 15l6-6 6 6',down:'M6 9l6 6 6-6',
 copy:'M8 8h13v13H8zM16 5V3H3v13h2',
 trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
 eye:'M2 12Q12-3 22 12 12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
 hidden:'M3 3l18 18M3 10l-1 2q6 8 13 6M9 6q7-2 13 6l-2 3',
 lock:'M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3',unlock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0',
 move:'M5 3l15 10-7 1-4 7z',
 cube:'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10',
 text:'M4 8V4h16v4M12 4v16M8 20h8',
 select:'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M6 12l6-5 6 5-6 5z',
 brush:'M9 14 19 3q3-1 2 2L11 16M10 15C3 11 7 20 2 20q10 3 8-5Z',
 edit:'M3 17 17 3l4 4L7 21H3zM14 6l4 4M12 21h9',
 split:'M3 4h7v16H3zM14 4h7v16h-7z',
 pin:'M12 22S4 14 4 9a8 8 0 1 1 16 0c0 5-8 13-8 13zM9 9h6m-3-3v6',
 expand:'M3 3h6M3 3v6M3 3l6 6M21 21h-6m6 0v-6m0 6-6-6M15 3h6v6M3 15v6h6',
 generate:'M3 7l4-4h14v14l-4 4H3zM8 12h8m-4-4v8',
 plan:'M10 3Q10 12 2 13 10 14 10 22 11 14 19 13 11 12 10 3ZM19 2v6m-3-3h6',
 flipX:'M12 2v20M8 5v14H2zM16 5v14h6z',flipY:'M2 12h20M5 8h14V2zM5 16h14v6z',
 solid:'M4 4h16v16H4zM4 20 20 4'
}
export const icon = key => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[key]+'"/></svg>'
for(const el of document.querySelectorAll('[data-icon]')) el.innerHTML=icon(el.dataset.icon)
let timer
export function notify(msg) {
  const el=$('notice')
  el.textContent=msg
  el.hidden=false
  clearTimeout(timer)
  timer=setTimeout(()=>el.hidden=true,4700)
}
export function modal(title,html){
  const m=$('modal')
  m.onclose=()=>{if(!m.open) m.replaceChildren()}
  m.innerHTML='<div class="heading"><h2 class="grow">'+esc(title)+'</h2><button title="Close">'+icon('close')+'</button></div>'+html
  m.querySelector('button').onclick=()=>m.close()
  m.showModal()
}
export function api(path,data,signal) {
  const options=data===undefined?{}:data instanceof FormData?{method:'POST',body:data}:
    {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}
  return request(path,{...options,signal})
}
export async function request(path,options){
  const r=await fetch('api/'+path,{cache:'no-store',...options})
  if(!r.ok){
    const detail=(await r.json().catch(()=>({}))).detail
    throw Object.assign(Error(Array.isArray(detail)?detail[0].msg:detail||'WanGP request failed ('+r.status+')'),{status:r.status})
  }
  return r.json()
}
export const upload=(file,trim=false,signal)=>sendPicture(file,trim?'assets?trim=true':'assets',signal)
export const uploadMask=file=>sendPicture(file,'assets?mask=true')
async function sendPicture(file,path,signal) {
  const form=new FormData()
  form.append('file',file,'picture')
  try{
    return await api(path,form,signal)
  }catch(error){
    // Image uploads are content-addressed. Only retry a dropped connection, never a
    // validation response, project save or generation request.
    if(!(error instanceof TypeError)) throw error
    await new Promise(resolve=>setTimeout(resolve,300))
    return api(path,form,signal)
  }
}
export const assetURL = key => 'api/assets/'+key
export function layer(kind,name,doc,extra={}){
  return {id:uid(),kind,name,asset:null,mask:null,x:doc.width/2,y:doc.height/2,w:doc.width,h:doc.height,
    rotation:0,flipX:false,flipY:false,opacity:1,blend:'source-over',visible:true,locked:false,smart_edges:false,
    text:'',font:'Arial',bold:true,align:'center',color:'#ffffff',brightness:100,contrast:100,saturation:100,warmth:0,shadow:0,...extra}
}
export const lettering = (doc,text) => layer('text',text.slice(0,45),doc,{text,w:doc.width*.8,h:doc.height*.16})
export const choices = (values,value) => Object.entries(values).map(([v,name])=>'<option value="'+esc(v)+'" '+(v===value?'selected':'')+'>'+esc(name)+'</option>').join('')
