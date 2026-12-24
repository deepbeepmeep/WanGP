// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,api,blob,esc,layer,makeCanvas,notify,uid,upload} from './ui.js'
import {previewItem,thumbnail,bindThumbnails} from './previews.js'
import {flatten,positionFragment} from './canvas.js'

async function rotate(doc,source,model,mode,angles){
  const {createPose}=await import('./pose.js')
  const pose=await createPose(source,model.mesh,mode,model.front)
  try{
    pose.turn(angles.yaw??pose.yaw,angles.pitch??pose.pitch)
    doc.layers[doc.layers.indexOf(source)]=await pose.capture()
  }finally{pose.dispose()}
}

// Only edit the job's detached document. Reuse the same raster composition,
// positioning, text rendering and textured mesh capture as the interactive tools.
async function build(job,compose){
  const {doc,target,step,result}=job.frame
  const {action}=step
  const source=doc.layers.find(l=>l.id===target)
  let id=target
  if(action==='add'){
    const {asset,width,height}=result.picture
    const scale=Math.min(doc.width/width,doc.height/height,1)
    doc.layers.push(layer('image','Reference',doc,{asset,w:width*scale,h:height*scale}))
    id=doc.layers.at(-1).id
  }else if(action==='solid'){
    doc.layers.push(layer('solid','Color',doc,{color:step.color}))
    id=doc.layers.at(-1).id
  }else if(action==='duplicate'||action==='copy'){
    const parts=action==='copy'?result.items:[null]
    for(const pic of parts){
      const copy={...source,id:uid(),mask:null,recipe:null,name:(source.name+' copy').slice(0,128)}
      if(pic) positionFragment(Object.assign(copy,{asset:pic.asset,isolated:true,pose:null,resize_method:''}),pic)
      doc.layers.push(copy)
      id=copy.id
    }
  }else if(action==='clear'||action==='brush'){
    source.mask=result.mask||null
  }else if(action==='object3d'||action==='relief'){
    const model=result.mesh?result:source.pose?.mode==='relief'?source.pose:await api('relief',{asset:source.asset})
    await rotate(doc,source,model,action==='relief'?'relief':'pbr',step)
  }else if(result.media||result.svg){
    return {doc,id:job.request.target,output:await outputPreview(job,result)}
  }else{
    for(const change of result.changes||[]){
      if(change.yaw==null&&change.pitch==null) continue
      const current=doc.layers.find(l=>l.id===change.id)
      await rotate(doc,current,current.pose,current.pose.mode,change)
    }
    const request={...step,target,source:action==='pin'?true:null}
    return compose({request,result,id:job.id},result.changes,doc)
  }
  return {doc,id}
}

async function outputPreview(job,result){
  const project=job.request.project
  if(result.svg){
    // Keep the download endpoint attachment-only. Decode as a passive image,
    // never inline model-generated SVG markup into the editor.
    const response=await fetch('api/projects/'+project+'/download/'+job.id)
    if(!response.ok) throw Error('Could not load the SVG for inspection.')
    const img=new Image()
    const url=URL.createObjectURL(new Blob([await response.blob()],{type:'image/svg+xml'}))
    try{
      img.src=url
      await img.decode()
      const scale=Math.min(1,1024/Math.max(img.width,img.height))
      const c=makeCanvas(Math.max(1,img.width*scale),Math.max(1,img.height*scale))
      c.getContext('2d').drawImage(img,0,0,c.width,c.height)
      return blob(c)
    }finally{URL.revokeObjectURL(url)}
  }
  const url='api/gallery/'+encodeURIComponent(result.media.id)+'?project='+project
  if(result.media.kind==='3d'){
    const {createPose}=await import('./pose.js')
    const pose=await createPose(layer('image','Model',job.frame.doc),null,'pbr',[0,0],url)
    try{return await blob(pose.canvas)}finally{pose.dispose()}
  }
  const video=document.createElement('video')
  video.muted=true
  video.src=url
  const wait=name=>new Promise((resolve,reject)=>{
    video['on'+name]=resolve
    video.onerror=()=>reject(Error('Could not inspect video frames.'))
  })
  try{
    await wait('loadeddata')
    const scale=512/Math.max(video.videoWidth,video.videoHeight)
    const w=Math.round(scale*video.videoWidth),h=Math.round(scale*video.videoHeight)
    const c=makeCanvas(w*2,h*2),g=c.getContext('2d')
    for(let i=0;i<4;i++){
      if(i){
        video.currentTime=video.duration*i*.32
        await wait('seeked')
      }
      g.drawImage(video,i%2*w,(i>>1)*h,w,h)
    }
    return blob(c)
  }finally{video.removeAttribute('src');video.load()}
}

const sent=new Map()
export async function renderDraft(job,compose){
  const {token,full}=job.frame,project=job.request.project
  if(sent.get(job.id)===token) return
  sent.set(job.id,token)
  if(sent.size>32) sent.delete(sent.keys().next().value)
  const path='projects/'+project+'/render/'+job.id
  try{
    const {doc,id,output}=full?job.frame:await build(job,compose)
    const selected=doc.layers.find(l=>l.id===id)
    const {asset}=await upload(output||await flatten(doc,full?Infinity:1024,selected))
    const {accepted}=await api(path,{token,source:asset,doc:full?null:doc,selected:id})
    const progress=$('draftProgress')
    if(accepted&&!full&&progress&&location.hash==='#'+project&&$('run').disabled){
      const item=previewItem({asset},job.frame.step.name||job.frame.step.action)
      progress.innerHTML=thumbnail(item)+'<small>'+esc(item.name)+'</small>'
      bindThumbnails(progress,[item])
    }
  }catch(error){
    try{await api(path,{token,error:error.message.slice(0,500)})}
    catch{sent.delete(job.id);notify(error.message)}
  }
}
