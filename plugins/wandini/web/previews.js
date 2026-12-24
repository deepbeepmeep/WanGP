// Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import {openMedia} from '../../viewer/media_viewer.js'
import {assetURL,download,esc,icon} from './ui.js'

export function previewItem({asset},name){
  return {url:assetURL(asset),kind:'image',name,filename:name.replace(/[\\/:*?"<>|]/g,'_')+'.png'}
}

export function preview(items,index){
  const actions=[{label:'Download',icon:icon('download'),run:item=>download(item.url,item.filename)}]
  openMedia(items[index],{items,actions})
}

export function thumbnail(item){
  return '<div class="picturePreview"><button type="button" class="viewPicture" title="View full image" aria-label="View '+esc(item.name)+'">'+
    '<img loading="lazy" src="'+item.url+'" alt=""></button>'+
    '<a href="'+item.url+'" download="'+esc(item.filename)+'" title="Download PNG" aria-label="Download '+esc(item.name)+'">'+icon('download')+'</a></div>'
}

export function bindThumbnails(root,items){
  root.querySelectorAll('.viewPicture').forEach((el,i)=>el.onclick=()=>preview(items,i))
}
