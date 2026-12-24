// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {makeCanvas} from './ui.js'

// Process each immutable raster once. The extra pixel on every side also
// covers edges that touch the tight crop of a SAM or 3D cutout.
const cache=new WeakMap()
export function smartEdges(image){
  if(cache.has(image)) return cache.get(image)
  const w=image.width+2,h=image.height+2
  const canvas=makeCanvas(w,h),out=canvas.getContext('2d')
  // Read strips from the original, never from a previously processed row.
  const rows=Math.max(1,Math.floor(512000/w))
  const src=makeCanvas(w,Math.min(rows,h)+4).getContext('2d',{willReadFrequently:true})
  const stride=w*4,offsets=[-4,4,-stride,stride]
  for(let y=0;y<h;y+=rows){
    const n=Math.min(rows,h-y)
    src.clearRect(0,0,w,n+4)
    src.drawImage(image,1,3-y)
    const data=src.getImageData(0,0,w,n+4).data
    const block=out.createImageData(w,n),pixels=block.data
    pixels.set(data.subarray(2*stride,(2+n)*stride))
    for(let i=3;i<pixels.length;i+=4){
      const k=i+2*stride,a=data[k]
      const left=data[k-4],right=data[k+4],up=data[k-stride],down=data[k+stride]
      const high=Math.max(left,right,up,down),low=Math.min(left,right,up,down)
      if(high<32||high-low<12&&Math.abs(a-high)<12) continue
      // Only bridge a gap strongly when it has support on opposite sides.
      // Else extend a fractional pixel, preserving fine strokes and soft mattes.
      const support=Math.max(Math.min(left,right),Math.min(up,down))
      const mean=(left+right+up+down)/4
      pixels[i]=Math.max(support,a+(mean-a)*(mean>a ? .86 : .22))
      if(a>high) continue
      // Sample along the inward normal. Avoid the old background color in
      // translucent fringes and never pull RGB from a transparent neighbor.
      let red=0,green=0,blue=0,total=0
      for(const d of offsets){
        const j=k+d
        if(!data[j]||data[j]<high*.75) continue
        const inner=j+d
        const useInner=data[inner]>=data[j]&&data[k-d]<data[j]
        const near=useInner?inner:j
        const weight=data[near]*(useInner?3:1)
        red+=data[near-3]*weight
        green+=data[near-2]*weight
        blue+=data[near-1]*weight
        total+=weight
      }
      const mix=Math.min(1,1-a/high+Math.max(0,a-low)/255*.32)
      pixels[i-3]+=(red/total-pixels[i-3])*mix
      pixels[i-2]+=(green/total-pixels[i-2])*mix
      pixels[i-1]+=(blue/total-pixels[i-1])*mix
    }
    out.putImageData(block,0,y)
  }
  cache.set(image,canvas)
  return canvas
}
