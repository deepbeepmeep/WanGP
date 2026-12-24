// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
// Worker canvases encode immediately, independent of the window's idle deadlines.
self.onmessage=async({data:{id,bitmap}})=>{
  try{
    const c=new OffscreenCanvas(bitmap.width,bitmap.height)
    c.getContext('2d').drawImage(bitmap,0,0)
    bitmap.close()
    self.postMessage({id,blob:await c.convertToBlob({type:'image/png'})})
  }catch(error){
    self.postMessage({id,error:error.message})
  }
}
