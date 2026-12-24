// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {assetURL,makeCanvas} from './ui.js'
import {outline} from './outline.js'

// Keep a single hit map and tight silhouettes for the whole review. The
// original, full-resolution masks stay on the server for the final cutouts.
export async function matchContours(source,keys,current){
  const entries=[]
  const scratch=makeCanvas(1,1),g=scratch.getContext('2d',{willReadFrequently:true})
  let w,h,labels
  for(const key of keys){
    const img=new Image()
    img.src=assetURL(key)
    await img.decode()
    if(!current()) return
    if(!labels){
      const k=Math.min(1,1536/Math.max(img.width,img.height))
      scratch.width=w=Math.max(1,Math.round(img.width*k))
      scratch.height=h=Math.max(1,Math.round(img.height*k))
      labels=new Uint8Array(w*h)
    }
    g.drawImage(img,0,0,w,h)
    const pixels=g.getImageData(0,0,w,h),data=pixels.data
    let left=w,right=0,top=h,bottom=0
    for(let i=0;i<labels.length;i++){
      const j=4*i
      data[j+3]=data[j]
      if(data[j]<128) continue
      const x=i%w,y=Math.floor(i/w)
      // SAM returns largest first. Prefer the smaller object at overlaps.
      labels[i]=entries.length+1
      left=Math.min(left,x)
      right=Math.max(right,x+1)
      top=Math.min(top,y)
      bottom=Math.max(bottom,y+1)
    }
    if(right<=left) continue
    const tile=makeCanvas(right-left,bottom-top),c=tile.getContext('2d')
    c.putImageData(pixels,-left,-top)
    c.globalCompositeOperation='source-in'
    c.fillStyle='#56ffc2'
    c.fillRect(0,0,tile.width,tile.height)
    const x=(left/w-.5)*source.w,y=(top/h-.5)*source.h
    const width=source.w*tile.width/w,height=source.h*tile.height/h
    const border=new Path2D()
    border.addPath(outline(tile).path,new DOMMatrix().translate(x+width/2,y+height/2).scale(width,height))
    entries.push({key,tile,x,y,width,height,border,selected:true})
  }
  if(!entries.length) throw Error('No visible objects found.')
  function hit({x,y},zoom){
    const u=(x/source.w+.5)*w,v=(y/source.h+.5)*h
    const at=(a,b)=>a>=0&&a<w&&b>=0&&b<h?entries[labels[Math.floor(b)*w+Math.floor(a)]-1]:null
    const inside=at(u,v)
    if(inside) return inside
    // Let a click on the visible outer stroke count at any zoom.
    for(const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]){
      const edge=at(u+2*a*w/(source.w*zoom),v+2*b*h/(source.h*zoom))
      if(edge) return edge
    }
  }
  return {source,entries,hit}
}

export function drawMatches(ctx,group,zoom){
  ctx.lineCap='round'
  for(const item of group.entries){
    const hover=item===group.hover
    if(item.selected){
      ctx.globalAlpha=hover ? .29 : .13
      ctx.drawImage(item.tile,item.x,item.y,item.width,item.height)
      ctx.globalAlpha=1
    }
    const width=(item.selected?1.9:1.2)+(hover ? .8 : 0)
    ctx.strokeStyle='#091e24cc'
    ctx.lineWidth=(width+1.9)/zoom
    ctx.stroke(item.border)
    ctx.strokeStyle=item.selected?'#8cffd2':hover?'#e1e4eb':'#c0c6cecb'
    ctx.lineWidth=width/zoom
    ctx.stroke(item.border)
  }
}
