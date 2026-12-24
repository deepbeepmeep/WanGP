// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {$,makeCanvas,layer,blob,upload} from './ui.js'

// A small, editable drawing assembled locally, also used for the start screen.
export function sample(){
  const width=1600,height=1040
  const doc={title:'Alpine light',width,height,layers:[]}
  const out=$('poster').getContext('2d')
  const parts=[]
  function part(name,paint){
    const c=makeCanvas(width,height),g=c.getContext('2d')
    paint(g)
    out.drawImage(c,0,0,800,520)
    parts.push({name,c})
  }
  function poly(g,fill,coords){
    g.fillStyle=fill
    g.beginPath()
    for(const [x,y] of coords) g.lineTo(x,y)
    g.closePath()
    g.fill()
  }
  const ridge=[[0,515],[208,445],[360,532],[575,366],[695,418],[958,217],[1076,361],[1130,348],[1190,463],[1356,392],[1600,530]]
  part('Sky',g=>{
    const grad=g.createLinearGradient(0,0,0,775)
    grad.addColorStop(0,'#38667c')
    grad.addColorStop(.52,'#f9b594')
    grad.addColorStop(1,'#ffdda0')
    g.fillStyle=grad
    g.fillRect(0,0,width,height)
  })
  part('Setting sun',g=>{
    g.fillStyle='#ffedb9'
    g.beginPath()
    g.arc(1140,300,196,0,Math.PI*2)
    g.fill()
    g.fillStyle='#ffe2ad7a'
    for(const [x,y,w] of [[985,175,500],[1100,222,500],[65,376,410],[0,387,220]]){
      g.beginPath()
      g.ellipse(x,y,w/2,4,0,0,Math.PI*2)
      g.fill()
    }
  })
  const title=layer('text','Alpine',doc,{text:'ALPINE',w:740,h:187,x:463,y:209,color:'#fff6d8'})
  out.fillStyle=title.color
  out.font='bold 89px Arial'
  out.textBaseline='middle'
  out.fillText(title.text,75,108,370)
  parts.push({title})
  part('The divide',g=>{
    poly(g,'#965c5d',[...ridge,[1600,1040],[0,1040]])
    poly(g,'#ffca97',[[695,418],[958,217],[870,380],[842,361],[752,460],[782,404]])
    poly(g,'#d38367',[[958,217],[1001,440],[897,540],[760,590]])
    poly(g,'#723f52',[[958,217],[1076,361],[1130,348],[1290,595],[1129,505],[1100,552],[1003,388]])
    poly(g,'#ffbe91',[[360,532],[575,366],[509,463],[493,447]])
    poly(g,'#663f53',[[0,515],[208,445],[320,599],[408,577],[575,366],[678,555],[874,658],[0,743]])
    poly(g,'#47384e',[[0,520],[180,526],[280,572],[500,610],[733,655],[1180,556],[1356,392],[1600,530],[1600,820],[0,820]])
  })
  part('Reflections',g=>{
    g.fillStyle='#eeaa75'
    g.fillRect(0,693,width,350)
    for(let i=0;i<42;i++){
      g.fillStyle=i%3?'#ffc989':'#fff3af'
      g.fillRect(1080+Math.sin(i*81)*100,695+i*8,40+i*3,2+i%4)
    }
    for(let i=0;i<80;i++){
      g.fillStyle='#723f5240'
      g.fillRect((i*521)%1580,697+(i*73)%340,35+i*2,2)
    }
  })
  part('Pine headlands',g=>{
    let n=7
    const rnd=()=>((n=n*16807%2147483647)/2147483647)
    for(const [color,x0,x1,y0,y1,h] of [['#23434d',0,790,548,727,75],['#1b3842',1040,1600,763,542,143],['#102836',0,870,695,995,274],['#0c202a',1100,1600,1040,828,329]]){
      g.fillStyle=color
      for(let x=x0;x<x1;x+=5){
        const t=(x-x0)/(x1-x0),y=y0+(y1-y0)*t+15*Math.sin(t*7)
        const shore=Math.max(y0,y1)+15
        g.fillRect(x,y,6,shore-y)
        const height=(.12+rnd())*h*(x0?t:1-t)
        for(let j=0;j<4;j++){
          const top=y-height+height*j*.19,b=top+height*.43,r=height*(.046+j*.026)
          poly(g,color,[[x,top],[x-r,b],[x+r,b]])
        }
      }
    }
  })
  return async()=>{
    doc.layers=await Promise.all(parts.map(async p=>p.title||layer('image',p.name,doc,{asset:(await upload(await blob(p.c))).asset})))
    return structuredClone(doc)
  }
}
