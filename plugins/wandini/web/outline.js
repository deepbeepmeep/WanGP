// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {makeCanvas} from './ui.js'

export const corners=[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]

// Marching squares. The four edges of a cell are top, right, bottom, left.
// Opposite opaque corners stay separate so holes and disconnected pieces survive.
const edges=[[],[3,0],[0,1],[3,1],[1,2],[3,0,1,2],[0,2],[3,2],
  [2,3],[2,0],[0,1,2,3],[2,1],[1,3],[1,0],[0,3],[]]
const outlines=new WeakMap()

// Trace once per immutable raster, including a transparent border around a tight
// crop. Normalized coordinates keep the same contour through every transform.
export function outline(image){
  if(outlines.has(image)) return outlines.get(image)
  const k=Math.min(1,1024/Math.max(image.width,image.height))
  const w=Math.max(1,Math.round(image.width*k)),h=Math.max(1,Math.round(image.height*k))
  const g=makeCanvas(w+2,h+2).getContext('2d')
  g.drawImage(image,1,1,w,h)
  const data=g.getImageData(0,0,w+2,h+2).data
  const path=new Path2D(),grips=corners.slice(),best=[Infinity,Infinity,Infinity,Infinity]
  const stride=4*(w+2),xs=[],ys=[]
  for(let y=0;y<=h;y++){
    let i=y*stride+3
    for(let x=0;x<=w;x++,i+=4){
      const code=(data[i]>24?1:0)|(data[i+4]>24?2:0)|
        (data[i+stride+4]>24?4:0)|(data[i+stride]>24?8:0)
      if(!code||code===15) continue
      const u=x/w-.5,v=y/h-.5
      xs[0]=xs[2]=u
      ys[1]=ys[3]=v
      xs[1]=u+.5/w
      xs[3]=u-.5/w
      ys[0]=v-.5/h
      ys[2]=v+.5/h
      const pairs=edges[code]
      for(let j=0;j<pairs.length;j+=2){
        const a=pairs[j],b=pairs[j+1]
        path.moveTo(xs[a],ys[a])
        path.lineTo(xs[b],ys[b])
      }
      for(let j=0;j<4;j++){
        const d=(u-corners[j][0])**2+(v-corners[j][1])**2
        if(d<best[j]){
          best[j]=d
          grips[j]=[u,v]
        }
      }
    }
  }
  const shape=best[0]===Infinity?null:{path,grips}
  outlines.set(image,shape)
  return shape
}
