// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import * as THREE from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {blob,upload,clamp} from './ui.js'
import {redraw,positionFragment,prepare} from './canvas.js'

// Reverse positionFragment to recover the pivot, even after 2D scaling, flipping or rotation.
function projection(target,span,size){
  const layer={...target,mask:null,isolated:true}
  if(target.pose){
    const [x,y,w,h]=target.pose.frame
    layer.w/=w
    layer.h/=h
    const dx=(x+w/2-.5)*layer.w*(layer.flipX?-1:1),dy=(y+h/2-.5)*layer.h*(layer.flipY?-1:1)
    const a=layer.rotation*Math.PI/180
    layer.x-=dx*Math.cos(a)-dy*Math.sin(a)
    layer.y-=dx*Math.sin(a)+dy*Math.cos(a)
  }else{
    layer.w=layer.h=span*Math.min(target.w/size.x,target.h/size.y)
  }
  return layer
}

export async function createPose(target,mesh,mode,front=[0,0],url='api/meshes/'+mesh){
  const response=await fetch(url)
  if(!response.ok) throw Error('Could not load this 3D object.')
  const manager=new THREE.LoadingManager()
  manager.setURLModifier(url=>{
    if(!url.startsWith('blob:')) throw Error('Only embedded textures are supported.')
    return url
  })
  const {scene:model}=await new GLTFLoader(manager).parseAsync(await response.arrayBuffer(),'')
  // Match the source view first. Interactive angles then rotate around the visible object's center.
  model.rotation.set(THREE.MathUtils.degToRad(front[1]),THREE.MathUtils.degToRad(front[0]),0,'XYZ')
  const box=new THREE.Box3().setFromObject(model,true)
  const size=box.getSize(new THREE.Vector3()),span=size.length()*1.025
  if(!Number.isFinite(span)||!Math.min(size.x,size.y)) throw Error('This mesh has no visible surface.')
  model.position.sub(box.getCenter(new THREE.Vector3()))
  const scene=new THREE.Scene(),pivot=new THREE.Group()
  pivot.add(model)
  scene.add(pivot)
  // The reconstructed color already carries much of the source lighting. A soft key
  // preserves its detail without picking out individual facets of the inferred surface.
  const native=mode==='pbr'
  const light=new THREE.DirectionalLight(0xfff8ef,native ? .45 : 1.65)
  light.position.set(-2,3,4)
  scene.add(new THREE.HemisphereLight(0xffffff,native?0xf5f6fb:0xe3e8fa,native?2.25:2.1),light)
  model.traverse(m=>{
    if(!m.isMesh) return
    if(!m.geometry.attributes.normal) m.geometry.computeVertexNormals()
    if(mode==='relief'&&m.material.map) m.material.map.wrapS=m.material.map.wrapT=THREE.ClampToEdgeWrapping
  })
  const camera=new THREE.OrthographicCamera(-span/2,span/2,span/2,-span/2,0,span*3)
  camera.position.z=span
  const layer=projection(target,span,size)
  const {w,h,x,y}=layer
  const previous=mesh===target.pose?.mesh?target.pose:null
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
  let environment
  if(native){
    const room=new RoomEnvironment(),generator=new THREE.PMREMGenerator(renderer)
    try{
      environment=generator.fromScene(room,.12)
      scene.environment=environment.texture
      scene.environmentIntensity=.1
    }finally{
      room.dispose()
      generator.dispose()
    }
  }
  const canvas=renderer.domElement
  const preview=clamp(Math.round(Math.max(w,h)),384,768)
  function render(side){
    if(canvas.width!==side) renderer.setSize(side,side,false)
    pivot.rotation.set(THREE.MathUtils.degToRad(o.pitch),THREE.MathUtils.degToRad(o.yaw),0,'YXZ')
    renderer.render(scene,camera)
  }
  let frame
  const o={mode,mesh,front,layer,canvas,
    changed:()=>o.yaw!==(previous?.yaw||0)||o.pitch!==(previous?.pitch||0)||layer.w!==w||layer.h!==h||layer.x!==x||layer.y!==y,
    turn(yaw,pitch){
      o.yaw=yaw-360*Math.round(yaw/360)
      o.pitch=pitch-360*Math.round(pitch/360)
      if(!frame) frame=requestAnimationFrame(()=>{
        frame=null
        render(preview)
        redraw()
      })
    },
    resize(k){
      layer.w=w*k
      layer.h=h*k
      redraw()
    },
    async capture(){
      // Reusing the placed raster for translations also avoids tiny changes to the
      // cropped bounds when a different machine reopens a portable project.
      if(previous&&o.yaw===previous.yaw&&o.pitch===previous.pitch&&layer.w===w&&layer.h===h){
        if(layer.x===x&&layer.y===y) return target
        return {...target,x:target.x+(layer.x-x),y:target.y+(layer.y-y)}
      }
      cancelAnimationFrame(frame)
      frame=null
      const side=clamp(Math.ceil(Math.max(layer.w,layer.h)),768,2560)
      render(side)
      const pic=await upload(await blob(canvas),true)
      const [,,left,top]=pic.frame||[side,side,0,0]
      if(!pic.frame) throw Error('The rendered object is empty. Try a different angle.')
      const pose={mesh,mode,front,source:target.pose?.source||target.asset,yaw:o.yaw,pitch:o.pitch,frame:[left/side,top/side,pic.width/side,pic.height/side]}
      const placed=positionFragment({...layer,asset:pic.asset,pose},pic)
      if(Math.max(placed.w,placed.h)>65536) throw Error('Reduce the object size before placing it.')
      await prepare({layers:[placed]})
      return placed
    },
    dispose(){
      cancelAnimationFrame(frame)
      environment?.dispose()
      model.traverse(m=>{
        if(!m.isMesh) return
        m.geometry.dispose()
        for(const value of Object.values(m.material)){
          if(value?.isTexture){
            value.image?.close?.()
            value.dispose()
          }
        }
        m.material.dispose()
      })
      renderer.dispose()
      renderer.forceContextLoss()
    }
  }
  o.yaw=previous?.yaw||0
  o.pitch=previous?.pitch||0
  render(preview)
  return o
}
