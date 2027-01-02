const {invoke} = window.__TAURI__.core;
const {listen} = window.__TAURI__.event;
const systemDark=window.matchMedia?.("(prefers-color-scheme: dark)");
function applyTheme(theme){
  const dark=theme==="dark"||theme==="system"&&!!systemDark?.matches;
  const resolved=dark?"dark":"light";
  if(document.documentElement&&document.documentElement.dataset.theme!==resolved)document.documentElement.dataset.theme=resolved;
  return dark;
}
applyTheme(window.__WANGP_THEME__??"system");
const OFFICIAL_REPOSITORY="https://github.com/deepbeepmeep/WanGP";
const state = {
  page:"overview", preferences:{installations:[],selected:null,port:7860}, jobs:new Map(), pending:new Map(),
  hardware:null, catalog:null, inspection:null, versions:[], storage:null, preview:null, demo:null, message:null, runtime_error:null,
  form:{source:"",root:"",release_id:"",profile:"",device:"",extras:true,environment:"auto",operation:"install"},
  registration:{root:"",python:""}, detected:{environments:[],loading:false,error:null}, managerUpdate:undefined, latest:undefined, selectedLog:null, consoleExpanded:false, progressExpanded:false, launchDraft:null, preferencesDraft:null, authenticationDraft:{password:""}, savingPreferences:false,
  conda:{environments:[],warnings:[],loading:false,loaded:false,error:null},
  renderedView:null, scrollPositions:new Map(), flowKey:"install", flows:new Map(), panels:new Map(),
  preparing:false, retention:null, latestChecking:false, managerChecking:false,
  disk:null, diskReview:null, forgetRoot:null, forgetting:false
};
state.remote={manual:false,kind:"github",repository:OFFICIAL_REPOSITORY,commit:"",choices:[],page:1,has_more:false,catalog_id:null,loaded_repository:null};
const initialForm={...state.form},initialRemote={...state.remote};
state.flows.set("install",{form:state.form,remote:state.remote,catalog:null,preview:null});
for(const key of ["form","remote","catalog","preview"])Object.defineProperty(state,key,{get(){return state.flows.get(state.flowKey)[key];},set(value){state.flows.get(state.flowKey)[key]=value;}});
function selectFlow(page){
  if(!["install","maintenance"].includes(page))return;
  state.flowKey=page==="install"?"install":"maintenance:"+(selected()?.root||"");
  if(!state.flows.has(state.flowKey)){
    const flow={form:{...initialForm,root:selected()?.root||"",operation:"update"},remote:{...initialRemote,choices:[]},catalog:null,preview:null};
    if(selected()?.test_workspace){Object.assign(flow.remote,{manual:true,kind:"local"});flow.form.source=selected().demo_releases?.[0]?.path||"";flow.form.profile="Demo";}
    state.flows.set(state.flowKey,flow);
  }
}
const currentFlow=()=>state.flows.get(state.flowKey);
const viewKey=()=>state.page+(state.page==="install"&&state.registerView?":registration":"");
const applyLabel=plan=>plan.operation==="repair"?"Repair":plan.operation==="install"?(state.catalog?.profiles.Demo?"Install test installation":"Install WanGP"):plan.operation==="rollback"?"Restore this version":plan.operation==="update"?(state.preview?.startAfter?"Update &amp; Start":"Update WanGP"):"Apply changes";
const icons = {
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5"/>',
  moon:'<path d="M20.7 14.2A9 9 0 0 1 9.8 3.3a9 9 0 1 0 10.9 10.9Z"/>',
  home:'<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/><path d="M9 21v-8h6v8"/>',
  install:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  maintain:'<path d="M20 7a6 6 0 0 1-8 8l-6 6-3-3 6-6a6 6 0 0 1 8-8l-4 4 3 3z"/>',
  diagnostic:'<path d="M3 12h4l3-8 4 16 3-8h4"/>',
  activity:'<path d="M5 4h14v17H5zM9 9h6M9 13h6M9 17h3"/>',
  settings:'<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3"/><circle cx="15" cy="17" r="3"/>',
  box:'<path d="m3 7 9-4 9 4-9 5zM3 7v10l9 4 9-4V7M12 12v9M7 5l10 5"/>',
  play:'<path d="m8 4 13 8-13 8z"/>',
  copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M16 8V3H3v13h5"/>',
  storage:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
  save:'<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h12l4 4v12a2 2 0 0 1-2 2Z"/><path d="M7 3v6h10V3M7 21v-8h10v8"/>',
  minimize:'<path d="M5 12h14"/>',
  expand:'<path d="M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5"/>',
  collapse:'<path d="M3 8h5V3M21 8h-5V3M8 21v-5H3M16 21v-5h5"/>'
};
const esc = value => String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
// Templates contain only our markup; all worker/user text is escaped at its insertion point.
const html = (template,values={}) => template.replace(/\{(\w+)\}/g,(_,key)=>values[key]??"");
const svg = name => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+(icons[name]||icons.box)+'</svg>';
const pretty = value => esc(JSON.stringify(value,null,2));
const selected = () => state.preferences.installations.find(x=>x.root===state.preferences.selected);
const usesConda = item => item?.maintenance==="conda"||item?.ownership==="conda"||Boolean(item?.inspection?.conda_environment);
const canMaintain = item => item?.ownership==="managed"||["conda","venv"].includes(item?.maintenance)||["conda","venv"].includes(item?.ownership);
const server = () => [...state.jobs.values()].find(x=>x.action==="launch"&&!x.done&&x.args?.root===selected()?.root);
// Compare exact revisions first. A checkout outside this catalog page can
// have the same version as the latest build without being that build.
function updatesFor(item){
  const builds=state.latest?.versions||[],release=String(item?.release||"");
  const version=release.match(/^\d+(?:\.\d+)*/)?.[0],commit=item?.commit||release.match(/(?:^|-)([0-9a-f]{7,40})$/)?.[1];
  const index=commit?builds.findIndex(x=>x.commit.startsWith(commit)):-1;
  const newer=index>=0?builds.slice(0,index):version?builds.filter(x=>newerVersion(x.version,version)):[];
  const latest=builds[0],verified=latest&&!state.latest.stale&&state.latest.catalog_origin!=="bundled";
  const available=!!verified&&newer[0]===latest&&!item.test_workspace;
  const status=item.test_workspace?"demo":state.latestChecking?"checking":state.latest===undefined?"unchecked":
    !verified?"offline":available?"available":index===0?"current":"unknown";
  return {version,commit,installed:builds[index],latest,newer,status,available:status==="available",same:latest?.version===version};
}
function checkWanGP(){
  if(state.latestChecking)return state.latestCheck;
  state.latestChecking=true;render();
  state.latestCheck=run("latest_versions").then(value=>{
    state.latest=value;
    if(value.versions?.length&&!value.stale&&value.catalog_origin!=="bundled")state.checkedAt=new Date();
  }).catch(()=>{state.latest=null;}).finally(()=>{state.latestChecking=false;render();});
  return state.latestCheck;
}
async function checkManager(){
  if(state.managerChecking)return;
  state.managerChecking=true;render();
  try{state.managerUpdate=await run("manager_update");}
  catch{state.managerUpdate=null;}
  finally{state.managerChecking=false;render();}
}
const automaticChecks=()=>state.preferences.check_updates_on_startup!==false;
function autoCheckWanGP(){
  if(automaticChecks()&&selected()&&!selected().test_workspace)checkWanGP();
}
function buildLabel(version,commit,build){
  const date=build?.date?new Date(build.date).toLocaleDateString(undefined,{day:"numeric",month:"short",year:"numeric"}):"";
  return '<strong>'+esc(version||"Unknown")+'</strong>'+(commit?'<code>'+esc(commit.slice(0,8))+'</code>':'')+(date?'<span>'+esc(date)+'</span>':'');
}
function noteText(text){
  // Only render simple formatting on escaped text. All links open through the fixed README action.
  return esc(text).replace(/!?\[([^\]\n]+)\]\([^)\n]*\)/g,"$1").replace(/^#{3,6} (.+)$/gm,"<strong>$1</strong>")
    .replace(/\*\*([^*\n]+)\*\*/g,"<strong>$1</strong>").replace(/\*([^*\n]+)\*/g,"<em>$1</em>")
    .replace(/`([^`\n]+)`/g,"<code>$1</code>").replace(/^- /gm,"• ");
}
function releaseNotes(news){
  const entries=state.latest?.release_notes;
  const notes=Array.isArray(entries)?entries.filter(x=>typeof x?.title==="string"&&typeof x.text==="string").slice(0,4):[];
  const full=button("wangp-notes",notes.length?"Full notes on GitHub ↗":"View WanGP release notes on GitHub ↗","text-link");
  const published=notes.length?'<details class="release-notes" data-panel="notes"><summary>WanGP release notes · v'+esc(notes[0].version)+'</summary>'+
    '<ul>'+notes.map(x=>'<li><h3>'+esc(x.title)+'</h3><p>'+noteText(x.text)+'</p></li>').join("")+'</ul>'+full+'</details>':full;
  const builds=news.newer.length?news.newer:[news.latest];
  const commits=builds.map(x=>'<li><div>'+buildLabel(x.version,x.commit,x)+'</div><p>'+esc(x.message||"No commit message.")+'</p></li>').join("");
  return '<div class="build-info">'+published+'<details class="release-notes" data-panel="commits"><summary>Build history</summary><ul>'+commits+'</ul></details></div>';
}
function updateSummary(item,home){
  const news=updatesFor(item),{status,latest,available}=news,live=server();
  const blocked=busyJob()||state.runtime_error||item.pending_operation||live||state.preparing;
  const titles={current:"WanGP is up to date",available:news.same?"Newer WanGP build available":"WanGP update available",checking:"Checking for updates…",unchecked:"WanGP is installed",offline:"Unable to check for updates",unknown:"Installed build unverified",demo:"Test installation"};
  const icon=status==="current"?'<path d="m5 12 4 4L19 6"/>':available?icons.install:status==="checking"?'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>':icons.box;
  const latestKnown=latest&&!["checking","offline","demo"].includes(status);
  const versions='<div class="builds"><div><span>Installed</span>'+buildLabel(news.version||item.release,news.commit,news.installed)+'</div>'+
    (latestKnown?'<div><span>Latest</span>'+buildLabel(latest.version,latest.commit,latest)+'</div>':'')+'</div>';
  const checked=state.checkedAt&&status!=="demo"?'<span class="last-check">Last checked '+esc(state.checkedAt.toLocaleString())+'</span>':"";
  const hint=status==="unchecked"?"Updates haven’t been checked yet.":
    status==="unknown"?"This installation doesn’t match a recent official build. You can compare versions under Update WanGP.":
    status==="offline"?"The official build list is unavailable. You can still start your installed version.":
    available&&!canMaintain(item)?"Update this checkout with Git.":"";
  let actions="";
  if(home&&live){
    actions=(live.server_url?button("open-app","Open in App","primary")+button("open-browser","Open in Browser"):
      '<span class="pill purple"><span class="spinner"></span>'+(live.stopping?"Stopping…":"Starting WanGP…")+'</span>')+
      button("stop",live.stopping?"Stopping…":"Stop","danger",live.stopping);
  }else if(home&&item.pending_operation){
    actions=button("recover","Recover installation","primary",busyJob());
  }else{
    const offer=available&&canMaintain(item);
    if(offer&&(home||!state.preview))actions+=button(home?"update-start":"prepare-latest",home?"Update &amp; Start":"Review update","primary",blocked);
    if(home)actions+=button("start",svg("play")+(offer?"Start current version":"Start WanGP"),offer?"":"primary",blocked);
    if(!item.test_workspace&&(!home||!offer)&&(home||!state.preview))actions+=button("check-updates",status==="offline"?"Retry":"Check for updates","",state.latestChecking||busyJob()||state.runtime_error);
  }
  const rollback=item.rollback_count;
  const history=canMaintain(item)&&home?button("view-history",rollback?rollback+" saved version"+(rollback===1?"":"s")+" · Rollback":"Saved versions and rollback","text-link",busyJob()):"";
  return '<section class="card launch-card '+status+'"><div class="launch-heading"><div class="launch-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+icon+'</svg></div>'+
    '<div><div class="eyebrow">'+esc(item.test_workspace?"Sample":item.name)+'</div><h1 role="status">'+(item.pending_operation?"Recovery needed":titles[status])+'</h1></div>'+
    (live?.server_url?'<span class="pill green">Server ready</span>':"")+'</div>'+versions+
    (hint?'<p class="build-hint">'+esc(hint)+'</p>':"")+
    (latestKnown?releaseNotes(news):"")+
    (actions?'<div class="actions launch-actions">'+actions+'</div>':"")+
    (home&&live?.server_url?'<p class="hint">'+esc(live.server_url)+' · Same server in both views</p>':"")+
    (home&&live&&!live.server_url?'<div class="launch-progress"><div class="progress"></div></div>':"")+
    (history||checked?'<div class="launch-footer">'+history+checked+'</div>':"")+'</section>';
}
function managerStatus(){
  const checking=state.managerChecking,unchecked=state.managerUpdate===undefined,version=state.managerUpdate?.version;
  const available=version&&newerVersion(version,state.version||"0");
  const label=checking?"Checking…":unchecked?"Not checked":!version?"Unable to check":available?"Version "+esc(version)+" available":"Up to date";
  return '<section class="card manager-row"><h2>WanGP Manager <span>'+esc(state.version)+'</span></h2><span class="pill '+(!checking&&version?(available?"amber":"green"):"")+'">'+label+'</span>'+
    (available?button("view-manager-update","View update","small"):button("manager-update",unchecked?"Check Manager":version?"Check again":"Retry","small",checking||state.runtime_error))+'</section>';
}
const busyJob = () => [...state.jobs.values()].find(x=>!x.done&&["preview","apply","recover","environment_usage","manager_storage","remove_version","set_retention","demo","register","sources","catalog"].includes(x.action));
const launchLog = () => [...state.jobs.values()].reverse().find(x=>x.action==="launch"&&x.args?.root===selected()?.root);
const usingRemote = () => !state.remote.manual||state.remote.kind==="github";
const sourceArgs = () => usingRemote()?{repository:state.remote.repository,commit:state.remote.commit}:{source:state.form.source,release_id:state.form.release_id};
const disabled = value => value?"disabled":"";
const option = (value,label,current) => html('<option value="{value}" {selected}>{label}</option>',{value:esc(value),label:esc(label),selected:value===current?"selected":""});
const button = (action,label,style="",off=false,attributes="") => html('<button data-action="{action}" class="{style}" {off} {attributes}>{label}</button>',{action,style,off:disabled(off),attributes,label});
const iconButton = (action,icon,label,off=false,attributes="") => button(action,svg(icon),"icon-button",off,'title="'+esc(label)+'" aria-label="'+esc(label)+'" '+attributes);
const heading = (label,title,description,extra="") => html('<div class="page-head"><div><div class="eyebrow">{label}</div><h1>{title}</h1><p>{description}</p></div>{extra}</div>',{label,title,description,extra});
const notice = (message,type="") => '<div class="notice '+type+'">'+message+'</div>';
const hardwareNotices = () => (state.hardware?.notices||[]).map(message=>notice(esc(message))).join("");  // e.g. a paging file too small for an integrated GPU
const field = (group,key,label,placeholder="",kind=null) => html('<div class="field"><label for="{id}">{label}</label><div class="input-action"><input id="{id}" data-group="{group}" data-key="{key}" value="{value}" placeholder="{placeholder}" autocomplete="off">{browse}</div></div>',{
  id:group+"-"+key,group,key,label,value:esc(state[group][key]),placeholder:esc(placeholder),
  browse:kind?button("browse","Browse…","",false,'data-group="'+group+'" data-key="'+key+'" data-kind="'+kind+'"'):""
});
const selectField = (key,label,choices,current) => html('<div class="field"><label for="form-{key}">{label}</label><select id="form-{key}" data-group="form" data-key="{key}">{choices}</select></div>',{key,label,choices:choices.map(x=>option(x[0],x[1],current)).join("")});
function progressMarkup(){
  const job=busyJob();
  if(!job){
    const plan=state.preview?.plan;
    return plan&&["install","maintenance"].includes(state.page)&&!state.registerView?'<section id="progress-area" class="operation-dock ready" aria-label="Installation ready"><div class="row"><div><strong>Ready · '+esc(plan.target_release_id)+'</strong><p class="path">'+esc(plan.installation_root)+'</p><p>'+(plan.source_only?'Restore files from the local cache.':plan.kernel_changes?kernelAction(plan)+'.':plan.reuse_environment?'Reuse the compatible environment.':'Create a new environment.')+' '+plan.changes.length+' source file change'+(plan.changes.length===1?'':'s')+'.</p></div>'+button('apply',applyLabel(plan),'primary',server()||state.runtime_error)+'</div></section>':'<div id="progress-area"></div>';
  }
  const progress=operationProgress(job);
  return '<section id="progress-area" class="operation-dock" aria-label="Installation progress"><div class="row"><div class="operation-heading" role="status"><span class="spinner"></span><strong id="progress-title">'+esc(progress.title)+'</strong></div><div class="operation-actions">'+button('toggle-progress',state.progressExpanded?'Hide output':'Show output','small')+(job.action==="remove_version"?"":button('cancel','Cancel','quiet small',false,'data-id="'+job.id+'"'))+'</div></div><p id="progress-message">'+esc(progress.message)+'</p><div id="operation-meter" class="operation-meter '+(progress.total?'determinate':'')+'"><progress id="operation-progress" aria-label="Current step progress" '+(progress.total?'max="'+progress.total+'" value="'+progress.completed+'"':'')+'></progress><div class="progress" role="progressbar" aria-label="Current step in progress"></div></div><p id="progress-output" class="operation-output">'+esc(progress.output)+'</p>'+(state.progressExpanded?'<pre id="operation-log" class="log" tabindex="0" aria-label="Installation output">'+esc(jobLog(job))+'</pre>':'')+'</section>';
}
function operationProgress(job){
  const last=[...job.events].reverse().find(e=>e.title)||{};
  const line=[...job.events].reverse().find(e=>e.type==="log"&&e.text.trim());
  return {title:last.title||({preview:"Preparing Installation",apply:"Installing WanGP",environment_usage:"Checking Environments",manager_storage:"Checking Storage",remove_version:"Removing Saved Version",recover:"Recovering Installation",demo:"Preparing Test Installation",register:"Reading Installation",sources:"Finding WanGP Versions",catalog:"Reading Installation Configuration"}[job.action]),
    message:last.message||({building_environment:"Creating Python and downloading the required packages.",validating_environment:"Checking installed packages and GPU compatibility.",caching_release:"Saving source files for installation and rollback.",backing_up:"Saving the previous version before applying changes.",activating:"Activating the prepared version."}[last.phase])||"Working… Live output appears below as it becomes available.",
    total:Number.isFinite(last.total)&&last.total>0?last.total:null,completed:Math.max(0,last.completed||0),
    output:line?line.text.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g,"").split(/[\r\n]+/).filter(x=>x.trim()).at(-1)?.slice(-220)||"":""};
}
function updateOperationProgress(){
  const job=busyJob();if(!job)return;
  const current=operationProgress(job);
  for(const [id,text] of [["progress-title",current.title],["progress-message",current.message],["progress-output",current.output]]){const node=document.getElementById(id);if(node)node.textContent=text;}
  document.getElementById("operation-meter")?.classList.toggle("determinate",!!current.total);
  const bar=document.getElementById("operation-progress");
  if(bar){if(current.total){bar.max=current.total;bar.value=current.completed;}else bar.removeAttribute("value");}
  const log=document.getElementById("operation-log");
  if(log){const bottom=log.scrollTop+log.clientHeight>=log.scrollHeight-30;log.textContent=jobLog(job);if(bottom)log.scrollTop=log.scrollHeight;}
}
function installationOptions(){
  const active=selected()?.root,counts=new Map();
  const title=item=>item.test_workspace?"Test installation":item.name;
  for(const item of state.preferences.installations)counts.set(title(item),(counts.get(title(item))||0)+1);
  return state.preferences.installations.map(item=>{
    const name=title(item);
    return option(item.root,counts.get(name)>1?name+" · "+item.root:name,active);
  }).join("");
}
function render(){
  const dark=applyTheme(state.preferences.theme??"system");
  const focused=document.activeElement?.id,caret=document.activeElement?.selectionStart;
  const scroll=document.scrollingElement;
  if(state.renderedView)state.scrollPositions.set(state.renderedView,scroll?.scrollTop||0);
  const logPositions=["server-log","live-log","operation-log"].map(id=>{const node=document.getElementById(id);return node?{id,top:node.scrollTop,bottom:node.scrollTop+node.clientHeight>=node.scrollHeight-30}:null;}).filter(Boolean);
  if(!state.preferences.installations.length&&!["preferences","storage"].includes(state.page)){state.page="install";selectFlow("install");}
  const nextView=viewKey(),sameView=state.renderedView===nextView;
  const scrollTop=state.scrollPositions.get(nextView)||0;
  state.renderedView=nextView;
  const nav=[["overview","home","Overview"],["install","install","Install / Add"],["maintenance","maintain","Update WanGP"],["storage","storage","Storage"],["diagnostics","diagnostic","Diagnostics"],["activity","activity","Activity"],["preferences","settings","Preferences"]]
    .filter(([page])=>state.preferences.installations.length||["install","preferences","storage"].includes(page));
  document.querySelector("#app").innerHTML=html(
    '<div class="shell" {shellState}><aside class="sidebar"><div class="brand"><img class="brand-icon" src="manager.png" alt=""><div><div class="brand-name">WanGP</div><div class="brand-sub">Manager</div></div></div><div class="nav-label">YOUR INSTALLATIONS</div><nav class="nav">{nav}</nav>{language}<div class="sidebar-bottom"><div><span class="dot {warn}"></span>{runtime}</div><div class="badge-label">VERSION {version} · EXPERIMENTAL</div>{managerNew}{star}</div></aside><main class="main"><header class="topbar"><div class="breadcrumb">WanGP Manager / <strong>{page}</strong></div><div class="topbar-tools">{picker}{toggle}</div></header><div class="content">{error}{message}{progress}{content}</div></main></div>{expandedConsole}<dialog id="close-dialog"><h2>Work is still running</h2><p>Keep Manager open, or stop its servers and cancel active operations before exiting. Interrupted installation work can be recovered when you return.</p><div class="actions">{keep}{exit}</div></dialog>',{
      shellState:state.consoleExpanded?'inert aria-hidden="true"':"",
      expandedConsole:state.consoleExpanded?consoleMarkup(launchLog(),"server-log","Start WanGP to see its console output here."):"",
      nav:nav.map(([page,icon,label])=>button("navigate",svg(icon)+label,state.page===page?"active":"",false,'data-page="'+page+'"')).join(""),
      language:window.wangpI18n?.select()??"",
      warn:state.runtime_error||state.runtime_pending?"warn":"",runtime:state.runtime_error?"Runtime needs attention":state.runtime_pending?"Checking local runtime…":"Local runtime ready",version:esc(state.version||"0.1.0"),
      managerNew:state.page!=="overview"&&state.managerUpdate&&newerVersion(state.managerUpdate.version,state.version||"0")?button("view-manager-update","Manager "+esc(state.managerUpdate.version)+" is available","text-link small manager-new"):"",
      star:button("github-star","★ Star WanGP on GitHub","text-link small manager-new",false,'title="Opens the WanGP project page in your browser"'),
      page:nav.find(x=>x[0]===state.page)?.[2],
      toggle:iconButton("toggle-theme",dark?"sun":"moon",dark?"Switch to light mode":"Switch to dark mode",state.savingPreferences||state.runtime_error,'id="toggle-theme"'),
      picker:state.preferences.installations.length?'<select id="installation-picker" aria-label="Active installation" '+disabled(busyJob()||state.preparing||state.forgetting)+'>'+installationOptions()+'</select>':'<span class="pill">WanGP installations</span>',
      error:state.runtime_error?notice(esc(state.runtime_error),"error"):"",
      message:state.message?'<div class="toast notice '+state.message.type+'" role="'+(state.message.type==="error"?'alert':'status')+'"><div class="row"><span>'+esc(state.message.text)+'</span>'+button("dismiss","×","quiet small",false,'aria-label="Dismiss notification"')+'</div></div>':"",
      progress:progressMarkup(),content:({overview,install,maintenance,storage:storagePage,diagnostics,activity,preferences}[state.page])(),
      keep:button("keep-open","Keep working"),exit:button("exit","Stop and exit","danger")
    });
  for(const panel of document.querySelectorAll?.("details[data-panel]")||[]){
    panel.open=!!state.panels.get(panelKey(panel.dataset.panel));
  }
  if(sameView&&focused){const input=document.getElementById(focused);if(input){input.focus({preventScroll:true});if(typeof caret==="number"&&input.setSelectionRange)try{input.setSelectionRange(caret,caret);}catch{}}}
  for(const position of logPositions){const node=document.getElementById(position.id);if(node)node.scrollTop=position.bottom?node.scrollHeight:position.top;}
  if(scroll)scroll.scrollTop=scrollTop;
}
function panelKey(name,root=selected()?.root){return root+"|"+name;}
document.addEventListener("toggle",event=>{
  const panel=event.target,name=panel.dataset?.panel;
  if(!name||!panel.isConnected||!!state.panels.get(panelKey(name))===panel.open)return;
  state.panels.set(panelKey(name),panel.open);
  if(name==="advanced"&&panel.open&&!state.catalog&&!busyJob()){
    const load=usingRemote()?loadSources():state.form.source?readCatalog():null;
    load?.catch(error=>notify(error.message,"error"));
  }
},true);
function overview(){
  const item=selected(),live=server();
  if(!item)return heading("WELCOME","Make room for creating.","Install WanGP, keep a known-good version, and get back to your work.")+html(
    '<section class="card hero"><div class="hero-header"><div><div class="pill purple">A home for your installations</div><div class="spacer"></div><h2>Your first installation starts here.</h2><p class="subtitle">Bring an existing WanGP installation into Manager, or set up a separate one. Your models, settings and outputs stay with you.</p><div class="actions">{setup}{register}</div></div><div class="hero-art">{box}</div></div></section><div class="section-caption">GET TO KNOW MANAGER</div><div class="grid2"><section class="card"><div class="icon-tile">{maintain}</div><h3>A way back when you need it</h3><p class="hint">Preview changes, try an older version and return to a saved checkpoint.</p></section><section class="card"><div class="icon-tile">{play}</div><h3>Try a small test installation</h3><p class="hint">Explore installation, launching and version switching with a tiny sample. No models or GPU downloads.</p>{demo}</section></div><p class="footer-note">This local preview uses source folders and prepared release bundles. Online release browsing will arrive with verified distribution.</p>',{
      setup:button("navigate","Set up WanGP","primary",false,'data-page="install"'),register:button("register-view","Add existing installation"),box:svg("box"),maintain:svg("maintain"),play:svg("play"),demo:button("demo","Prepare test installation →","text-link",busyJob()||state.runtime_error)
    });
  const info=item.inspection||state.inspection?.inspection;
  const details='<details data-panel="system" class="card overview-details"><summary>System information</summary><p class="path">'+esc(item.root)+'</p><div class="grid2">'+
    '<div><h3>'+(item.ownership==="managed"?"Managed installation":usesConda(item)?"Conda":"Registered Python")+'</h3><p class="metric-detail">'+esc(environmentDetails(info))+'</p></div>'+
    '<div><h3>Launch port</h3><p>'+esc(state.preferences.port)+'</p>'+button("navigate","View diagnostics","text-link",false,'data-page="diagnostics"')+'</div></div></details>';
  const logs=state.consoleExpanded?"":'<details data-panel="logs" class="card overview-details"><summary>Console &amp; logs</summary>'+consoleMarkup(launchLog(),"server-log","Start WanGP to see its console output here.")+'</details>';
  return updateSummary(item,true)+managerStatus()+details+logs+
    (item.test_workspace?notice("This test installation runs a small sample web page. It does not contain WanGP models or generation features."):"");
}
function install(){
  if(state.registerView)return heading("ADD EXISTING","Bring your installation.","Register its folder and Python environment without changing packages.")+
    '<section class="card">'+field("registration","root","WanGP folder","Folder containing wgp.py, or a managed installation root","folder")+button("detect-installation",state.detected.loading?"Finding environment…":"Detect environment","small",!state.registration.root||state.detected.loading)+localEnvironmentField()+'<details><summary>Choose another Conda environment or Python</summary>'+condaEnvironmentField()+field("registration","python","Python executable","Select the Python used by this installation","python")+'</details>'+
    '<div class="form-footer"><p class="hint">Your models, plugins and settings stay in place. Once added, choose Start WanGP or Update WanGP on the Overview page.</p>'+button("register","Add installation","primary",!state.registration.root||busyJob()||state.detected.loading)+'</div></section>'+button("new-view","← Set up a new installation","text-link");
  return heading("SET UP","Install or add WanGP.","Use an existing installation, or let Manager create a new one.")+'<section class="card existing-entry"><div><h2>Already have WanGP?</h2><p class="hint">Use your current installation, including Conda, uv, venv and Desktop setups. Keep your models and settings.</p></div>'+button("register-view","Use existing installation","primary",busyJob())+'</section>'+installForm(false)+review()+
    '<section class="installation-alternatives"><h2>Other ways to get started</h2><div><h3>Already have WanGP?</h3><p class="hint">Add its folder and Python environment to Manager.</p>'+button("register-view","Add existing installation","small")+'</div><details><summary>Try a lightweight test installation</summary><p class="hint">Creates a small sample web page to practice installation, launching and rollback. It does not install WanGP or download models or GPU packages.</p>'+button("demo","Prepare test installation","small",busyJob()||state.runtime_error)+'</details></section>';
}
function localEnvironmentField(){
  const detected=state.detected,current=state.registration.python;
  return '<div class="field detected-environment">'+(detected.error?notice(esc(detected.error),"error"):'')+(detected.environments.length?'<label for="local-environment">Environment found in this installation</label><select id="local-environment">'+option('','Choose an environment',current)+detected.environments.map(x=>option(x.interpreter,x.name+' · Python '+x.python+' · PyTorch '+(x.packages?.torch||'not installed')+(x.saved?' · Saved selection':''),current)).join('')+'</select><p class="hint">'+esc(current||'More than one environment may be available; choose the one you normally use.')+'</p>':state.registration.root&&!detected.loading?'<p class="hint">Choose Detect environment, or select another environment below.</p>':'')+'</div>';
}
function profileName(key,label){return /^(RTX|GTX)_\d{2}$/.test(key)?key.replace("_"," ")+"XX":label;}
function condaEnvironmentField(){
  const {environments,loading,loaded,error,warnings}=state.conda,current=state.registration.python;
  const key=value=>state.hardware?.platform==="win"?value.replace(/\\/g,"/").toLowerCase():value;
  const selectedEnvironment=environments.find(item=>key(item.python)===key(current));
  const choices=[option("","Use the installation's saved environment",current)];
  for(const item of environments)choices.push(option(item.python,item.name+" — "+item.prefix,selectedEnvironment?.python||current));
  if(current&&!selectedEnvironment)choices.push(option(current,"Manually selected Python",current));
  return '<div class="field"><div class="row"><label for="conda-environment">Conda environment</label>'+button("refresh-conda","Refresh","small",loading||state.runtime_error)+'</div><select id="conda-environment" '+disabled(loading)+'>'+choices.join("")+'</select><p class="hint" role="status">'+(loading?'<span class="spinner"></span> Finding Conda environments…':loaded?(environments.length?environments.length+" Conda environment"+(environments.length===1?"":"s")+" found. Select the one you use for this WanGP folder.":"No Conda Python environments found. You can browse to Python below."):"Choose an existing environment or browse to Python below.")+'</p><p class="hint">Discovery and registration do not install or change packages.</p>'+(error?notice(esc(error)+" You can still select Python manually.","error"):"")+warnings.map(message=>notice(esc(message))).join("")+'</div>';
}
function installForm(maintaining){
  const {form,remote}=state,profiles=state.catalog?.profiles||{},devices=state.hardware?.devices||[],online=usingRemote();
  const ready=state.catalog&&form.profile&&(online?remote.commit:form.source);
  const profile=profiles[form.profile];
  return '<fieldset class="install-fields" '+disabled(busyJob())+'><div class="installer"><section class="install-step" aria-labelledby="source-step"><div class="form-title"><span class="step">1</span><div><h3 id="source-step">Choose your WanGP version</h3><p class="hint">'+(remote.manual?'Choose a fork or a local source folder.':'The official repository is selected for you.')+'</p></div></div>'+
    '<div class="source-heading"><label for="repository">Repository</label><label class="check"><input type="checkbox" data-group="remote" data-key="manual" '+(remote.manual?'checked':'')+'>Manual source (forks / local folders)</label></div>'+
    (remote.manual?'<div class="field"><select aria-label="Source type" data-group="remote" data-key="kind">'+option('github','Public GitHub repository',remote.kind)+option('local','Local source or release folder',remote.kind)+'</select></div>':'')+
    (online?'<div class="input-action"><input id="repository" aria-label="Repository" data-group="remote" data-key="repository" value="'+esc(remote.repository)+'" '+(!remote.manual?'readonly':'')+'>'+button('sources','Load versions','',busyJob())+'</div><div class="spacer"></div><div class="field"><label for="source-version">Version to download</label><select id="source-version" data-group="remote" data-key="commit" '+disabled(busyJob()||!remote.choices.length)+'>'+(!remote.choices.length?'<option>Load available versions from GitHub</option>':remote.choices.map(x=>option(x.commit,x.label,remote.commit)).join(''))+'</select><p class="hint">'+(remote.choices.length?'20 builds per page, starting at WanGP 18.888. Each choice installs the exact revision shown.':'Choose Latest for the current version, or an older version to investigate a regression.')+'</p>'+(remote.choices.find(x=>x.commit===remote.commit)?.message?'<p class="commit-message">'+esc(remote.choices.find(x=>x.commit===remote.commit).message)+'</p>':'')+(remote.stale?'<p class="hint">Showing cached build history; the published catalog is unavailable.</p>':remote.origin==='bundled'?'<p class="hint">Showing the build history bundled with this preview.</p>':'')+'</div>'+(remote.has_more?button('older-sources','Show older versions','small',busyJob()):''):
      field('form','source','Source folder','Choose a WanGP checkout or release bundle','folder')+'<div class="row">'+button('catalog','Read source configuration','small',!form.source||busyJob())+'<span class="hint">'+esc(state.catalog?.release||'')+'</span></div>'+(!state.catalog?.bundled?field('form','release_id','Version label','For example, local-preview'):'')+
      (selected()?.test_workspace&&maintaining?'<div class="chips">'+selected().demo_releases.map(x=>button('demo-version','Test '+esc(x.version),'small',busyJob(),'data-source="'+esc(x.path)+'"')).join('')+'</div>':''))+
    '</section><section class="install-step" aria-labelledby="hardware-step"><div class="form-title"><span class="step">2</span><div><h3 id="hardware-step">Confirm your hardware</h3><p class="hint">Only GPUs detected on this computer are listed.</p></div></div>'+
    '<div class="grid2">'+selectField('device','GPU',[["",state.catalog?.profiles.Demo?'Sample installation — no GPU needed':state.hardware?'Choose a detected GPU':'Detecting GPUs…'],...devices.map(x=>[x.id,x.name+(x.memory_bytes?' · '+Math.round(x.memory_bytes/1024**3)+' GB':'' )])],form.device)+
    '<div class="field"><label>Installation profile · Automatic</label><div class="inferred-profile"><strong>'+esc(profile?profileName(form.profile,profile.label):(state.catalog?'No compatible profile':'Waiting for version configuration'))+'</strong></div></div></div>'+
    '<p class="profile-stack">'+esc(profile?'Python '+profile.python+' · '+profile.torch:'Select a version to find the right packages for your GPU.')+'</p>'+
    hardwareNotices()+
    (state.hardware&&state.catalog&&!form.profile?notice(devices.length?'This version has no supported profile for the selected GPU. Choose another detected GPU or version.':'No supported GPU was detected. Check the GPU driver, then refresh hardware.','error'):'')+
    button('refresh-hardware','Refresh hardware','small',busyJob())+
    '</section><section class="install-step" aria-labelledby="destination-step"><div class="form-title"><span class="step">3</span><div><h3 id="destination-step">'+(maintaining?'Update options':'Choose where to install')+'</h3><p class="hint">'+(maintaining?'Keep the current environment when compatible, or create a separate one.':'Python and packages will be installed automatically in this folder.')+'</p></div></div>'+
    (!maintaining?field('form','root','Installation folder','Choose a new or empty folder','folder'):
      '<div class="grid2">'+selectField('operation','Action',[["switch-version","Switch version / downgrade"],["update","Update"],...(selected()?.ownership==="managed"?[["repair","Repair files and rebuild environment"]]:[])],form.operation)+selectField('environment','Environment',[["auto","Automatic"],["current","Reuse current (if compatible)"],["new","Create a new environment"]],form.environment)+'</div>')+
    '<label class="check recommended-components"><input type="checkbox" data-group="form" data-key="extras" '+(form.extras?'checked':'')+'>Include recommended optional components</label>'+
    '<div class="form-footer"><p class="hint">'+(state.preview?'Preparation is complete. The summary is below; use '+applyLabel(state.preview.plan)+' in the bottom bar to continue.':(online?'Downloads WanGP source':'Reads the selected source')+' and resolves compatible packages. Some package metadata or wheels may also download. Installation starts only when you confirm the prepared result.')+'</p>'+(!state.preview?button('preview',maintaining?'Prepare changes':online?'Download and prepare':'Prepare installation','primary',!ready||(!maintaining&&!form.root)||busyJob()||server()||state.runtime_error):'')+'</div></section></div></fieldset>';
}

function kernelAction(plan){
  return plan.keep_kernels?"Keep newer kernels":plan.operation==="rollback"?"Restore saved kernels":"Update kernels in place";
}
function kernelReview(plan){
  if(!plan.kernel_changes?.length)return "";
  const rows=plan.kernel_changes.map(({name,before,after})=>'<li>'+esc(name)+' · '+esc(before.version)+(plan.keep_kernels?' (kept)':' → '+esc(after.version))+'</li>').join("");
  const toggle=plan.can_keep_kernels?button("rollback",plan.keep_kernels?"Restore saved kernel versions":"Keep newer kernels","small",busyJob(),'data-checkpoint="'+esc(plan.rollback_checkpoint)+'" data-keep="'+!plan.keep_kernels+'"'):"";
  return '<h3>Kernel wheels</h3><ul>'+rows+'</ul>'+(plan.operation==="update"?'<p class="hint">Only these wheels will change. Manager saves their previous files for rollback.</p>':toggle);
}
function review(){
  const data=state.preview;if(!data)return "";const p=data.plan;
  const modified=p.modified_files?.length||0;
  const affected=modified?(modified===p.changes.length?"modified":"modified or missing"):"missing";
  const repair=data.needs_repair?notice("Update paused. Choose Repair to restore the "+affected+" files, then retry the update."):"";
  const backup=modified?'<p>Manager will back up '+modified+' modified file'+(modified===1?'':'s')+' before replacement.</p><p class="path">'+esc(p.backup_directory)+'</p>':"";
  return repair+html('<section class="card review" id="installation-review"><div class="row"><h2>Prepared changes</h2><span class="pill purple">{operation}</span></div><p class="path">{root}</p><div class="review-summary"><div><span>Target version</span><strong>{version}</strong></div><div><span>Environment</span><strong>{environment}</strong></div><div><span>Source files</span><strong>{count}</strong></div></div>{kernels}{backup}<p class="hint">{checkpoint} Your application settings and media are preserved.</p><details><summary>Show affected files</summary><pre>{changes}</pre></details><div class="actions">{discard}</div></section>',{
    operation:esc(p.operation),root:esc(p.installation_root),version:esc(p.target_release_id),kernels:kernelReview(p),backup,environment:p.source_only?"Unchanged":p.kernel_changes?kernelAction(p):p.reuse_environment?(p.operation==="rollback"?"Restore saved environment":"Reuse validated environment"):p.environment_kind==="conda"?"Update a separate Conda clone":"Build a new environment",count:p.changes.length+" change"+(p.changes.length===1?"":"s"),
    checkpoint:p.source_only?"Repair uses the cached copy of the installed version.":p.previous_release_id?"Current version "+esc(p.previous_release_id)+" will remain available as a rollback checkpoint.":"A new managed installation will be created.",
    changes:p.changes.slice(0,100).map(x=>(x.before?x.after?"Change":"Remove":"Add")+"  "+esc(x.path)).join("\n")+(p.changes.length>100?"\n… and "+(p.changes.length-100)+" more":""),
    discard:button("discard-preview","Discard prepared changes","quiet",busyJob())
  });
}
function maintenance(){
  const item=selected();
  if(!item)return heading("MAINTENANCE","Keep a way back.","Manage releases and restore a known-good version.")+'<div class="card empty">'+svg("maintain")+'<h2>Add an installation first</h2><p>Managed installations have version switching, repair and rollback.</p>'+button("navigate","Set up WanGP →","text-link",false,'data-page="install"')+'</div>';
  if(!canMaintain(item))return heading("MAINTENANCE","Existing installation.","This checkout remains under your control.")+notice("Manager can launch and inspect this installation. Use its existing tools to update source or packages, or create a separate managed installation to test version switching.")+environmentPanel(item)+button("navigate","Create a managed installation","primary",false,'data-page="install"');
  return (state.preview?review():updateSummary(item,false))+
    (usesConda(item)?notice("Conda updates reuse your current environment when compatible. Manager can update eligible WanGP kernels in place. Other package changes require a separate clone. Stop WanGP and save or stash tracked source edits before updating."):"")+
    (server()?notice("Stop this installation before changing its version or environment."):"")+
    (item.pending_operation?notice("An interrupted operation needs recovery before this installation can launch. "+button("recover","Recover now"),"error"):"")+
    (item.ownership==="managed"&&!state.preview?'<section class="card"><div class="row"><h2>Repair installed files</h2>'+button("repair-source","Review repair","small",server()||busyJob()||state.preparing||item.pending_operation)+'</div><p class="hint">Restore missing or edited WanGP files from this local release. Your environment, settings and media stay in place.</p></section>':"")+
    '<details data-panel="advanced" class="card version-options"><summary>Choose another version or change dependencies</summary>'+installForm(true)+'</details>'+
    '<section id="saved-versions" class="card history"><div class="row"><h2>Saved versions and rollback</h2><div class="actions no-margin">'+
    (state.versions.length>1?button("scan-environments","Scan disk usage","small",busyJob()):"")+button("versions","Refresh history","small",server()||busyJob())+'</div></div>'+
    retentionControls()+(state.versions.length?'<ul class="list">'+state.versions.map(savedVersionRow).join("")+'</ul>':
      '<p class="hint">'+(server()?"Stop WanGP to manage saved versions.":state.retention?"Your first update will save the current version here for rollback.":"Checking saved versions…")+'</p>')+'</section>'+environmentPanel(item);
}

function diskSize(bytes){
  const units=["B","KiB","MiB","GiB","TiB"];
  let unit=0;
  while(bytes>=1024&&unit<units.length-1){bytes/=1024;unit++;}
  return bytes.toLocaleString(undefined,{maximumFractionDigits:2})+" "+units[unit];
}
function installationList(){
  return state.preferences.installations.map(item=>{
    const root=item.root,attr='data-root="'+esc(root)+'"';
    const running=[...state.jobs.values()].some(job=>job.action==="launch"&&!job.done&&job.args?.root===root);
    const locked=state.forgetting||state.preparing||busyJob()||running||state.runtime_error||state.runtime_pending;
    const review=state.forgetRoot===root;
    return '<div class="storage-item"><div class="storage-line"><div><strong>'+esc(item.name||root)+'</strong> '+
      (root===state.preferences.selected?'<span class="pill purple">Selected</span>':'')+
      '<div class="path">'+esc(root)+'</div></div>'+
      (running?'<span class="pill">Running</span>':review?'':button("forget","Forget installation","small",locked,attr))+'</div>'+
      (review?notice('<strong>Forget this installation?</strong> Manager will remove it from the list and leave all files in place. '+
        'Future cleanup will no longer check its shared environments. If the drive is temporarily offline, reconnect it instead.'+
        '<div class="actions">'+button("cancel-forget","Cancel","small",state.forgetting)+
        button("confirm-forget","Forget installation","danger small",locked,attr)+'</div>'):'')+'</div>';
  }).join("");
}
function storagePage(){
  const blocked=busyJob()||state.preparing||state.forgetting||state.runtime_error;
  const rows=state.disk?.rows;
  const list=(rows||[]).map(row=>{
    const attr='data-category="'+esc(row.key)+'"', isPreview=row.action==="previews";
    const action=isPreview?"Remove old previews":"Prune cache";
    const locked=blocked||server();
    const review=row.action&&state.diskReview===row.key;
    const detail=isPreview?'Remove '+row.expired+' unused preview'+(row.expired===1?'':'s')+' older than seven days? Open plans and saved versions are kept.':
      'Run uv cache prune here? It removes dangling package files and cached build environments. Packages may need to download again.';
    return '<div class="storage-item"><div class="storage-line"><div><strong>'+esc(row.label)+'</strong><div class="path">'+esc(row.path)+'</div></div>'+
      '<span class="storage-size">'+(row.bytes===null?'Unavailable':diskSize(row.bytes))+'</span>'+
      (row.action&&!review?button("review-storage",action,"small",locked,attr):'')+'</div>'+
      (row.error?'<p class="hint">'+esc(row.error)+'</p>':'')+
      (review?notice(detail+'<div class="actions">'+button("cancel-storage","Cancel","small",blocked)+
        button("clean-storage",action,"danger small",locked,attr)+'</div>'):'')+'</div>';
  }).join("");
  return heading("STORAGE","Disk usage","Check Manager folders and the selected installation. Shared files can count toward more than one folder.")+
    '<section class="card env-panel"><div class="row"><h2>Manager and installation files</h2>'+
    button("scan-storage",rows?"Scan again":"Scan disk usage","primary small",blocked)+'</div>'+
    '<p class="hint">Manager prepares updates on the installation drive and clears unused previews older than seven days when you prepare a new plan.</p>'+
    (server()?notice("Stop WanGP before cleaning caches or previews."):"")+list+
    '<p class="hint">For temporary uploads and video previews, open WanGP → Configuration → Outputs → Gradio Media Cache → Check Cache Size.</p></section>'+
    '<section class="card env-panel"><h2>Registered installations</h2><p class="hint">Forgetting an installation only removes its entry from Manager. You can add it again from Install / Add.</p>'+
    (installationList()||'<p>No registered installations.</p>')+'</section>';
}
async function scanStorage(clean=null){
  const root=selected()?.root||null;
  if(clean&&(!state.disk?.rows.some(row=>row.key===clean&&row.action)||root!==state.disk.root))return;
  state.diskReview=null;state.forgetRoot=null;state.message=null;
  const result=await run("manager_storage",{root,clean});
  if(state.page!=="storage"||(selected()?.root||null)!==root)return;
  state.disk=result;
  if(clean)notify("Cleanup finished. Folder sizes have been refreshed.");
  else render();
}
async function forgetInstallation(root){
  if(state.forgetting||!root||root!==state.forgetRoot)return;
  state.forgetting=true;render();
  try{
    const previous=state.preferences.selected, wasReviewing=!!state.storage, wasScanned=!!state.disk;
    state.preferences=await invoke("forget_installation",{root});
    state.forgetRoot=null;state.storage=null;state.disk=null;state.diskReview=null;
    for(const flow of state.flows.values())if(flow.preview?.plan?.installation_root===root)flow.preview=null;
    const key="maintenance:"+root;
    if(state.flowKey===key)selectFlow("install");
    state.flows.delete(key);
    if(previous!==state.preferences.selected){
      state.inspection=null;state.versions=[];state.retention=null;
      if(state.page==="maintenance"&&selected())await navigate("maintenance");
    }
    if(wasReviewing&&state.page==="maintenance"&&selected()&&canMaintain(selected()))await showEnvironments();
    if(wasScanned&&state.page==="storage")await scanStorage();
    notify("Removed "+root+" from Manager. All files were left in place.");
  }finally{state.forgetting=false;render();}
}
function environmentRow(group,storage,locked){
  const badges=[];
  if(group.active)badges.push('<span class="pill green">Active</span>');
  if(group.shared)badges.push('<span class="pill purple">Shared'+(group.instances.length>1?' · '+group.instances.length+' installations':' across releases')+'</span>');
  if(group.unused)badges.push('<span class="pill amber">'+(storage.warnings.length?'Usage unverified':'Unused')+'</span>');
  if(!group.owned)badges.push('<span class="pill">Imported / protected</span>');
  if(group.missing)badges.push('<span class="pill amber">Missing folder</span>');
  if(!badges.length)badges.push('<span class="pill">Retained</span>');
  const users=group.instances.map(instance=>{
    const here=instance.root===storage.root;
    const uses=instance.uses.map(use=>{
      const label=({active:"Active",saved:"Saved",cli:"CLI",registered:"Registered"})[use.kind];
      const text=label+' · '+esc(use.label);
      if(here&&storage.pinned?.includes(use.checkpoint))return '<span class="env-use">'+text+' · Pinned</span>';
      if(!here||use.kind!=="saved")return '<span class="env-use '+use.kind+'">'+text+'</span>';
      const checked=storage.review?storage.selection.checkpoints?.includes(use.checkpoint):storage.keys.has(use.checkpoint);
      return '<label class="env-use check"><input type="checkbox" data-version-key="'+esc(use.checkpoint)+'" '+(checked?'checked ':'')+disabled(locked)+'>'+text+'</label>';
    }).join("");
    return '<div class="env-user"><div><strong>'+esc(instance.name)+'</strong>'+(here?' <span class="hint">· Selected installation</span>':'')+'<p class="path">'+esc(instance.root)+'</p></div><div class="env-uses">'+uses+'</div></div>';
  }).join("");
  return '<article class="env-item"><div class="row"><div class="env-uses">'+badges.join("")+'</div>'+
    (group.bytes!=null?'<strong>'+diskSize(group.bytes)+' on disk</strong>':'')+'</div><p class="path">'+esc(group.path)+'</p>'+
    users+(group.unused?button("review-unused","Review removal","small",locked,'data-env-id="'+esc(group.id)+'"'):'')+'</article>';
}
function cleanupReview(review,locked){
  const paths=items=>items.map(path=>'<p class="path">'+esc(path)+'</p>').join("");
  return '<div id="cleanup-review" class="cleanup-review" tabindex="-1"><h3>Review removal</h3>'+
    '<p><strong>'+diskSize(review.freed)+' estimated space recovered</strong> · '+review.remove.length+' environment'+(review.remove.length===1?'':'s')+' · '+review.backups+' saved kernel package'+(review.backups===1?'':'s')+'</p>'+
    (review.versions.length?'<p>You will lose rollback to '+review.versions.map(v=>esc(v.label)).join(", ")+'.</p>':'')+
    (review.remove.length?'<h4>Delete permanently</h4>'+paths(review.remove):'')+
    (review.keep.length?'<h4>Keep shared or protected environments</h4>'+paths(review.keep):'')+
    '<p class="hint">Files linked elsewhere are excluded from the estimate. Removal cannot be undone.</p><div class="actions">'+
    button("confirm-cleanup","Confirm removal","danger small",locked)+button("cancel-cleanup","Cancel","small",busyJob())+'</div></div>';
}
function environmentPanel(item){
  const storage=state.storage?.root===item.root?state.storage:null;
  const off=busyJob()||item.pending_operation||state.runtime_error;
  const start='<section class="card env-panel"><div class="row"><h2>Manage environments</h2><div class="actions no-margin">'+
    button("environments",storage?"Refresh":"Show environments","small",off)+
    (storage?button("scan-environments","Scan disk usage","small",off)+button("hide-environments","Hide","quiet small",busyJob()):'')+'</div></div>';
  if(!storage)return start+'<p class="hint">See which WanGP installations and releases use each environment and review what you can remove.</p></section>';
  const locked=off||server()||storage.warnings.length;
  const unused=storage.environments.filter(group=>group.unused);
  return start+'<p class="hint">Manager checks registered installations, saved versions and named CLI environments. Select saved versions here to preview removal from this installation.</p>'+
    (storage.warnings.length?notice("Cleanup is unavailable until Manager can check all installations. "+storage.warnings.map(esc).join("<br>"),"error")+
      '<p class="hint">Reconnect temporarily unavailable drives. If you permanently removed an installation, you can forget it below.</p>'+installationList():"")+
    (storage.environments.map(group=>environmentRow(group,storage,locked||storage.review)).join("")||'<p>No environments found.</p>')+
    (storage.review?cleanupReview(storage.review,locked):'<div class="actions">'+
      button("review-versions","Remove selected versions ("+storage.keys.size+")","small",locked||!storage.keys.size)+
      button("review-unused","Remove unused environments ("+unused.length+")","small",locked||!unused.length)+'</div>')+'</section>';
}

function retentionControls(){
  const policy=state.retention;
  if(policy?.generation==null)return "";
  const locked=server()||busyJob()||selected().pending_operation||state.versions.some(x=>x.removing);
  const changed=policy.enabled!==(policy.keep!=null)||policy.enabled&&Number(policy.count)!==policy.keep;
  return '<fieldset class="retention" '+disabled(locked)+'><div class="row"><label class="check">'+
    '<input type="checkbox" data-group="retention" data-key="enabled" '+(policy.enabled?'checked':'')+'>Automatically remove older versions after successful updates</label>'+
    button("save-retention","Save rule","small",!changed,'id="save-retention"')+'</div>'+
    (policy.enabled?'<label class="keep-count" for="keep-count">Keep the last <input id="keep-count" type="number" min="1" step="1" data-group="retention" data-key="count" value="'+esc(policy.count)+'"> unpinned versions, plus all pinned versions</label>':'')+
    '<p class="hint">'+(policy.enabled?'Older rollback points are permanently removed on the next successful update of this installation. Shared environments are kept.':'Keep all saved versions until you remove them. Pin a working version to protect it.')+'</p></fieldset>';
}
function savedVersionRow(version){
  const attr='data-checkpoint="'+esc(version.checkpoint||"current")+'"';
  const disabled=server()||busyJob()||selected().pending_operation;
  const usage=state.storage?.version_usage?.[version.checkpoint||"current"];
  const pin=state.retention?.generation==null?"":button("pin-version",version.pinned?"Unpin":"Pin","small",disabled,attr+' data-pin="'+!version.pinned+'"');
  let description="Active source and environment",actions='<span class="pill green">Current</span>';
  if(!version.current){
    if(version.removing||currentFlow().removeCheckpoint===version.checkpoint){
      description=version.removing?"Removal is incomplete. Close any program using the old environment and retry.":"Remove this rollback version? Manager also deletes its environment if it owns it and no other version or registered installation uses it.";
      actions=button("remove-version",version.removing?"Finish removal":"Confirm removal","small danger",disabled,attr);
      if(!version.removing)actions+=button("cancel-removal","Cancel","small",disabled);
    }else{
      description="Retained rollback checkpoint";
      actions=button("rollback","Preview restore","small",disabled,attr)+(version.pinned?"":button("confirm-removal","Remove","small",disabled,attr));
    }
  }
  if(!version.removing&&(version.current||currentFlow().removeCheckpoint!==version.checkpoint))actions+=pin;
  if(version.pinned)description+=' · <strong class="pinned">Pinned</strong>';
  if(usage)description+='<br>'+diskSize(usage.bytes)+' including shared files'+(usage.freed!=null?' · '+diskSize(usage.freed)+' reclaimable':'');
  return html('<li><div class="version-main"><span class="version-node {current}"></span><div><strong>{release}</strong><p>{description}</p></div></div><div class="actions">{actions}</div></li>',{current:version.current?"current":"",release:esc(version.release_id),description,actions});
}
function diagnostics(){
  const hardware=state.hardware,info=state.inspection,packages=info?.inspection?.packages||{};
  return heading("DIAGNOSTICS","Know what is ready.","Inspect this computer and the selected installation.",button("refresh-diagnostics","Refresh checks"))+
    html('<div class="grid2"><section class="card"><div class="row"><h2>Manager runtime</h2><span class="pill {runtimeClass}">{runtime}</span></div><p class="hint">Bundled Python and uv are checked before the worker starts.</p><div class="path-block path">{data}</div></section><section class="card"><h2>This computer</h2><div class="metric-value">{ram}</div><p class="hint">{platform}</p></section></div><div class="spacer"></div><section class="card"><h2>Detected GPUs</h2><ul class="list">{gpus}</ul>{gpuNotices}<p class="footer-note">Hardware detection does not establish GPU execution or generation quality.</p></section><section class="card"><div class="row"><h2>Selected environment</h2><span class="pill">{status}</span></div><p class="path">{python}</p><p class="metric-detail">{environment}</p>{error}{packages}<p class="footer-note">These are interpreter and package metadata checks. Server readiness and generation validation are separate.</p></section><div class="actions">{export}<span class="hint">Includes local paths and operation logs. Saved locally; never uploaded.</span></div>',{
      runtimeClass:state.runtime_error?"amber":"green",runtime:state.runtime_error?"Needs attention":"Verified",data:esc(state.data_directory),
      ram:hardware?.ram_bytes?Math.round(hardware.ram_bytes/1024**3)+" GB RAM":"Waiting for hardware check",platform:esc(hardware?[hardware.platform,hardware.machine].join(" · "):""),
      gpus:(hardware?.devices||[]).map(x=>'<li><div><strong>'+esc(x.name)+'</strong><p>'+esc(x.id)+'</p></div><span class="pill">'+(x.memory_bytes?Math.round(x.memory_bytes/1024**3)+" GB":esc(x.vendor))+'</span></li>').join("")||'<li><p class="hint">No device inventory yet. Run Refresh checks.</p></li>',gpuNotices:hardwareNotices(),
      environment:esc(environmentDetails(info?.inspection)),status:esc(info?.inspection?.status||"Not checked"),python:esc(info?.python||selected()?.python||"Add an installation to inspect its environment."),error:info?.inspection?.error?notice(esc(info.inspection.error),"error"):"",
      packages:Object.keys(packages).length?'<table><thead><tr><th>Package</th><th>Installed version</th></tr></thead><tbody>'+Object.entries(packages).filter(([,v])=>v).map(([k,v])=>'<tr><td>'+esc(k)+'</td><td>'+esc(v)+'</td></tr>').join("")+'</tbody></table>':"",export:button("export","Export diagnostic report…")
    });
}
function environmentDetails(info){
  if(!info)return "Checking environment…";
  if(info.status!=="inspected")return info.error||"Environment unavailable";
  return ["Python "+info.python,"PyTorch "+(info.packages.torch||"not installed"),"CUDA "+(info.cuda||(info.packages.torch?"not included in this PyTorch build":"not installed")),...(info.conda_environment?["Conda: "+info.conda_environment]:[])].join("\n");
}
// Console text as a terminal shows it: output chunks joined as they came (they carry their own line ends), a carriage return or a
// cursor move rewriting the line it points at (progress bars), other escape sequences (colours) dropped.
function terminalText(text){
  const lines=[""];let row=0,col=0;
  for(const m of text.matchAll(/\x1b\[([0-9;?]*)[ -\/]*([@-~])|\x1b[@-_]?|\r?\n|\r|[^\x1b\r\n]+/g)){
    const s=m[0],n=parseInt(m[1])||1;
    if(s.endsWith("\n")){row++;col=0;if(row===lines.length)lines.push("");}
    else if(s==="\r")col=0;
    else if(m[2]==="A"||m[2]==="F"){row=Math.max(0,row-n);if(m[2]==="F")col=0;}
    else if(m[2]==="B"||m[2]==="E"){row+=n;while(lines.length<=row)lines.push("");if(m[2]==="E")col=0;}
    else if(m[2]==="G")col=n-1;
    else if(m[2]==="K")lines[row]=m[1]==="2"?"":m[1]==="1"?" ".repeat(col)+lines[row].slice(col):lines[row].slice(0,col);
    else if(!m[2]&&s[0]!=="\x1b"){const line=lines[row];lines[row]=line.slice(0,col).padEnd(col)+s+line.slice(col+s.length);col+=s.length;}
  }
  return lines.join("\n");
}
function jobLog(job){
  let text="";
  for(const e of job.events){
    if(e.type==="log"){text+=e.text;continue;}
    const line=[e.title,e.message].filter(Boolean).join(" — ")||(e.type==="finished"?"Operation "+(e.result?.status||"completed")+(e.result?.error?": "+e.result.error.message:""):e.type==="server_ready"?"Server ready: "+e.url:"");
    if(line)text+=(text&&!text.endsWith("\n")?"\n":"")+line+"\n";
  }
  return terminalText(text).slice(-180000);
}
function consoleMarkup(job,id,placeholder){
  const attributes='data-id="'+(job?.id||"")+'"';
  const actions=[
    iconButton("copy-console","copy","Copy console",!job,attributes),
    iconButton("save-console","save","Save console",!job,attributes),
    state.consoleExpanded ? iconButton("minimize-manager","minimize","Minimize Manager") : "",
    iconButton("toggle-console",state.consoleExpanded?"collapse":"expand",state.consoleExpanded?"Exit full-screen console (Esc)":"Full-screen console",false,'id="console-size"')
  ].join("");
  return '<section class="console'+(state.consoleExpanded?' console-fullscreen':'')+'" aria-label="Console"><div class="row"><h3>Console</h3><div class="console-actions">'+actions+'</div></div><pre id="'+id+'" class="log" tabindex="0" aria-label="WanGP console">'+esc(job?jobLog(job):placeholder)+'</pre><p class="hint">Recent console output · Copy and Save include the text shown here.'+(state.consoleExpanded?' · Press Esc to return.':'')+'</p>'+(state.consoleExpanded&&state.message?'<p class="console-feedback" role="status">'+esc(state.message.text)+'</p>':"")+'</section>';
}
async function setConsoleExpanded(enabled){
  const log=document.getElementById("server-log");
  const position=log?{top:log.scrollTop,bottom:log.scrollTop+log.clientHeight>=log.scrollHeight-30}:null;
  await invoke("set_console_fullscreen",{enabled});
  state.consoleExpanded=enabled;render();
  const restored=document.getElementById("server-log");
  if(position&&restored)restored.scrollTop=position.bottom?restored.scrollHeight:position.top;
  document.getElementById("console-size")?.focus({preventScroll:true});
}
function activity(){
  const jobs=[...state.jobs.values()].reverse(),active=jobs.find(x=>x.id===state.selectedLog)||jobs[0];
  return heading("ACTIVITY","Every step, in view.","Follow operations and inspect their results.")+
    '<section class="card"><div class="field"><label for="log-picker">Operation</label><select id="log-picker">'+(jobs.map(x=>option(x.id,x.action+" · "+(x.done?x.result?.status||"Complete":"Running")+" · "+x.id.slice(0,8),active?.id)).join("")||'<option>No operations yet</option>')+
    '</select></div><pre id="live-log" class="log">'+esc(active?jobLog(active):"Operations will appear here as you use Manager.")+'</pre>'+
    (active&&!active.done&&active.action!=="remove_version"?'<div class="actions">'+button("cancel",active.action==="launch"?"Stop server":"Cancel operation","danger",false,'data-id="'+active.id+'"')+'</div>':"")+
    (active?.result?'<details><summary>Result details</summary><pre>'+pretty(active.result)+'</pre></details>':"")+'</section><p class="footer-note">The live view keeps recent events. Durable installation journals remain with each managed installation.</p>';
}
function savedLaunchOptions(){return {listen:false,verbose:false,authentication:false,password_mode:"generated",debug_deepy:false,telemetry:false,...state.preferences.launch_options,debug_directory:state.preferences.launch_options?.debug_directory||state.data_directory+"/logs/deepy",telemetry_file:state.preferences.launch_options?.telemetry_file||state.data_directory+"/logs/telemetry.log"};}
function savedAppPreferences(){
  const p=state.preferences;
  return {port:String(p.port),app_without_gpu:!!p.app_without_gpu,app_window_mode:p.app_window_mode??"windowed",
    theme:p.theme??"system",theme_in_browser:p.theme_in_browser??true,check_updates_on_startup:p.check_updates_on_startup??true,
    update_kernel_wheels:p.update_kernel_wheels??true,restore_modified_on_repair:p.restore_modified_on_repair??false};
}
function preferencesDirty(){
  return !!state.authenticationDraft.password
    || !!state.preferencesDraft&&Object.entries(savedAppPreferences()).some(([key,value])=>state.preferencesDraft[key]!==value)
    || !!state.launchDraft&&Object.entries(savedLaunchOptions()).some(([key,value])=>state.launchDraft[key]!==value);
}
function updatePreferenceStatus(){
  const dirty=preferencesDirty(),save=document.querySelector('[data-action="save-launch-options"]'),discard=document.querySelector('[data-action="discard-preferences"]'),status=document.getElementById('preferences-status');
  if(save)save.disabled=!dirty||state.savingPreferences;
  if(discard)discard.disabled=!dirty||state.savingPreferences;
  if(status)status.textContent=state.savingPreferences?'Saving…':dirty?'Unsaved changes — saved settings still apply until you save.':'All preferences saved.';
}
function preferences(){
  state.launchDraft??=savedLaunchOptions();
  state.preferencesDraft??=savedAppPreferences();
  const draft=state.launchDraft;
  const launchOption=(key,label,help)=>'<div class="field"><label class="check" for="launch-'+key+'"><input id="launch-'+key+'" type="checkbox" data-group="launchDraft" data-key="'+key+'" '+(draft[key]?'checked':'')+'>'+label+'</label><p class="hint">'+help+'</p></div>';
  return heading("PREFERENCES","Make yourself at home.","Choose how Manager launches WanGP and opens its app window.")+
    '<fieldset class="preferences-fields" '+disabled(state.savingPreferences)+'><section class="card"><h2>Appearance</h2>'+
    '<div class="field"><label for="theme">Theme</label><select id="theme" data-group="preferencesDraft" data-key="theme">'+
    option('system','System',state.preferencesDraft.theme)+option('light','Light',state.preferencesDraft.theme)+option('dark','Dark',state.preferencesDraft.theme)+'</select>'+
    '<p class="hint">Applies to Manager and new WanGP app windows. System follows your device. Use the sun or moon in the header to switch and save immediately.</p></div>'+
    '<label class="check" for="theme-in-browser"><input id="theme-in-browser" type="checkbox" data-group="preferencesDraft" data-key="theme_in_browser" '+(state.preferencesDraft.theme_in_browser?'checked':'')+'>Apply theme to WanGP in browser</label>'+
    '<p class="hint">Open in Browser uses the selected theme for the new WanGP page only. Your browser settings and open tabs stay unchanged.</p></section>'+
    '<section class="card"><h2>Launching</h2><p class="hint">Open in App and Open in Browser connect to the same running server.</p><div class="spacer"></div><div class="field"><label for="port">Server port</label><input id="port" type="number" min="1024" max="65535" data-group="preferencesDraft" data-key="port" value="'+esc(state.preferencesDraft.port)+'"></div>'+
    launchOption('listen','Accessible on the local network','Connect from another device on your network. Adds --listen.')+'</section>'+
    '<section class="card"><h2>Updates</h2><div class="field"><label class="check" for="check-updates-on-startup"><input id="check-updates-on-startup" type="checkbox" data-group="preferencesDraft" data-key="check_updates_on_startup" '+(state.preferencesDraft.check_updates_on_startup?'checked':'')+'>Check for updates on startup</label>'+
    '<p class="hint">Check WanGP and Manager in the background. You can always check each one manually from Overview.</p></div>'+
    '<label class="check" for="update-kernels"><input id="update-kernels" type="checkbox" data-group="preferencesDraft" data-key="update_kernel_wheels" '+(state.preferencesDraft.update_kernel_wheels?'checked':'')+'>Update compatible WanGP kernels in place</label><p class="hint">When only WanGP kernel wheels need upgrading, Automatic keeps the same private environment and saves the previous kernels for rollback. Turn this off to create a separate environment for package changes.</p>'+
    '<label class="check" for="restore-modified"><input id="restore-modified" type="checkbox" data-group="preferencesDraft" data-key="restore_modified_on_repair" '+(state.preferencesDraft.restore_modified_on_repair?'checked':'')+'>Automatically restore modified files during Repair</label>'+
    '<p class="hint">Manager backs up local edits before replacing them. Leave this off to review and confirm replacements. Updates always stop if a repair is needed.</p></section>'+
    '<section class="card"><h2>App window</h2><div class="field"><label for="app-window-mode">Window mode</label><select id="app-window-mode" data-group="preferencesDraft" data-key="app_window_mode">'+
    option('windowed','Windowed',state.preferencesDraft.app_window_mode)+option('maximized','Maximized',state.preferencesDraft.app_window_mode)+option('fullscreen','Full screen',state.preferencesDraft.app_window_mode)+'</select>'+
    '<p class="hint">Applies when Open in App creates a window. In full screen, press Alt+F4 to close the window and keep the server running.</p></div>'+
    '<div class="field"><label class="check" for="app-without-gpu"><input id="app-without-gpu" type="checkbox" data-group="preferencesDraft" data-key="app_without_gpu" '+(state.preferencesDraft.app_without_gpu?'checked':'')+'>Run the App window without the graphics card</label>'+
    '<p class="hint">Leaves the graphics memory the App window would use to WanGP. Pages and video previews are then drawn by the processor, so scrolling and playback can be less smooth. Open in Browser is not affected: your browser has its own setting.</p>'+
    (!!state.preferences.app_without_gpu!==!!state.app_without_gpu_active?'<p class="hint" role="status"><strong>Restart Manager to apply this change.</strong></p>':'<p class="hint">Applies when Manager starts.</p>')+'</div></section>'+
    '<section class="card"><h2>Authentication</h2>'+launchOption('authentication','Require a password','Optional password protection for the WanGP web interface.')+
    (draft.authentication?'<div class="field"><label for="password-mode">Password</label><select id="password-mode" data-group="launchDraft" data-key="password_mode">'+option('generated','Generate a password at every launch',draft.password_mode)+option('custom','Use my own password',draft.password_mode)+'</select></div>'+
    (draft.password_mode==='custom'?'<div class="field"><label for="custom-password">Custom password</label><input id="custom-password" type="password" autocomplete="new-password" data-group="authenticationDraft" data-key="password" value="'+esc(state.authenticationDraft.password)+'" placeholder="'+(state.preferences.password_saved?'Password saved — leave blank to keep it':'Enter your password')+'"><p class="hint">'+(state.platform==='linux'?'Saved in your desktop keyring.':'Saved with Windows protection for your user account.')+'</p></div>':'<p class="hint">WanGP generates a fresh password and displays it in the launch console.</p>'):'')+'</section>'+
    '<section class="card"><h2>Debug</h2>'+launchOption('verbose','Detailed console','Adds --verbose 2.')+
    launchOption('debug_deepy','Deepy debug logs','Adds --debug-deepy and enables verbose level 2.')+
    (draft.debug_deepy?field('launchDraft','debug_directory','Deepy log folder','Choose where Deepy saves its debug logs','folder'):'')+
    launchOption('telemetry','Deepy telemetry','Enable detailed decode, MTP, CUDA-memory and GPU diagnostics. Also enables verbose level 2 and saves console output locally; nothing is uploaded.')+
    (draft.telemetry?field('launchDraft','telemetry_file','Telemetry output file','Choose a .log or .txt file','log')+'<p class="hint">Output is appended to this file while WanGP runs. Detailed decode telemetry appears when Deepy is used.</p>':'')+'</section>'+
    '<div class="preference-save"><div class="actions">'+button('save-launch-options',state.savingPreferences?'Saving…':'Save preferences','primary',!preferencesDirty()||state.savingPreferences)+button('discard-preferences','Discard changes','quiet',!preferencesDirty()||state.savingPreferences)+'</div><p id="preferences-status" class="hint" role="status">'+(state.savingPreferences?'Saving…':preferencesDirty()?'Unsaved changes — saved settings still apply until you save.':'All preferences saved.')+'</p><p class="hint">Existing scripts/args.txt settings still apply unless an enabled Manager option overrides them.</p></div></fieldset>'+
    '<section class="card"><h2>Update WanGP Manager</h2><p>Installed Manager: <strong>'+esc(state.version)+'</strong></p>'+(state.managerUpdate?'<p role="status">'+(newerVersion(state.managerUpdate.version,state.version)?'Manager '+esc(state.managerUpdate.version)+' is available.':'You have the latest Manager version.')+'</p>':'')+'<p class="hint">Download the latest installer, close Manager, then run it. It updates Manager in place and keeps your installation list and preferences. You do not need to uninstall first. WanGP itself is updated from Update WanGP in the sidebar.</p><div class="actions">'+button('manager-update','Check for Manager updates','',busyJob())+button('manager-download','Download latest Manager')+'</div></section>'+ '<aside class="manager-information" aria-label="Manager information"><h2>Manager information</h2><p class="hint">Information only. These locations are managed automatically and are not editable preferences.</p><dl><dt>App version</dt><dd>WanGP Manager '+esc(state.version)+'</dd><dt>Installation list and preferences</dt><dd><code>'+esc(state.data_directory.replace(/[\\/]+$/,'')+'/preferences.json')+'</code></dd><dt>Per-installation records</dt><dd>The .manager folder inside each managed installation stores its active version, environment and rollback history.</dd></dl><p class="hint">Add existing installations and create test installations from the Install / Add page. Generation workspaces remain inside WanGP.</p></aside>';
}
function newerVersion(candidate,current){
  const a=candidate.split('.').map(Number),b=current.split('.').map(Number);
  for(let i=0;i<Math.max(a.length,b.length);i++){if((a[i]||0)!==(b[i]||0))return (a[i]||0)>(b[i]||0);}
  return false;
}

function notify(text,type="success"){state.message={text,type};render();}
const backgroundJob=action=>["inspect","hardware","manager_update","latest_versions"].includes(action)&&state.page!=="activity";
async function run(action,args={}){
  if(state.runtime_pending)await state.runtimeCheck;
  if(state.runtime_error)throw new Error(state.runtime_error);
  if(action==="preview"||action==="manager_storage"){
    args={...args,protected:[...state.flows.values()].map(flow=>flow.preview?.preview_id).filter(Boolean)};
  }
  const id=await invoke("start_job",{action,args}),existing=state.jobs.get(id);
  state.jobs.set(id,{id,action,done:false,events:[],...existing,args});
  if(!backgroundJob(action))render();
  if(existing?.done){if(existing.result?.error||["failed","cancelled","recovery_required"].includes(existing.result?.status))throw new Error(existing.result.error?.message||existing.result.status);return existing.result;}
  return await new Promise((resolve,reject)=>state.pending.set(id,{resolve,reject}));
}
function ensureHardware(){
  if(state.hardware)return Promise.resolve(state.hardware);
  if(!state.hardwareCheck)state.hardwareCheck=run("hardware").then(value=>{
    state.hardware=value;inferProfile();render();return value;
  }).finally(()=>{state.hardwareCheck=null;});
  return state.hardwareCheck;
}
async function readCatalog(){
  const args=sourceArgs(),flow=currentFlow();
  flow.catalog=null;flow.preview=null;
  const catalog=await run("catalog",args);
  flow.catalog=catalog;
  if(flow===currentFlow()){inferProfile();render();}
}
async function loadCondaEnvironments(){
  if(state.conda.loading||state.runtime_error)return;
  state.conda.loading=true;state.conda.error=null;render();
  try{
    const result=await run("conda_environments");
    Object.assign(state.conda,{environments:result.environments,warnings:result.warnings,loaded:true});
  }catch(error){state.conda.error=error.message||String(error);}
  finally{state.conda.loading=false;render();}
}
async function detectInstallation(){
  const root=state.registration.root;if(!root)return;
  const request={environments:[],loading:true,error:null};
  state.registration.python="";state.detected=request;render();
  try{
    const result=await run("detect_installation",{root});
    if(root!==state.registration.root||state.detected!==request)return;
    state.registration.root=result.root;state.registration.python=result.python||"";
    state.detected.environments=result.environments;
  }catch(error){if(root===state.registration.root&&state.detected===request)request.error=error.message||String(error);}
  finally{if(state.detected===request){request.loading=false;render();}}
}
function launchWanGP(item){
  const {root,python}=item;
  state.panels.set(panelKey("logs",root),true);
  const failed=message=>{
    state.panels.set(panelKey("logs",root),true);
    if(selected()?.root===root)notify(message,"error");
  };
  run("launch",{root,python,port:state.preferences.port}).then(result=>{
    if(result.status==="crashed")failed("WanGP stopped unexpectedly (exit "+result.returncode+"). See Console & logs.");
    else render();
  }).catch(error=>failed(error.message||String(error)));
}
function confirmRestoration(plan){
  const dialog=document.createElement("dialog");
  dialog.setAttribute("aria-labelledby","repair-title");
  dialog.innerHTML='<form method="dialog"><h2 id="repair-title">Replace modified WanGP files?</h2>'+
    '<p>Repair will replace these files with the installed version.</p><pre class="repair-files">'+plan.modified_files.map(esc).join("\n")+
    '</pre><p>Manager will save your edits here before replacing the files.</p><p class="path">'+esc(plan.backup_directory)+'</p>'+
    '<div class="actions"><button value="cancel" autofocus>Cancel</button><button class="primary" value="restore">Back up and replace</button></div></form>';
  document.body.append(dialog);
  return new Promise(resolve=>{
    dialog.addEventListener("close",()=>{dialog.remove();resolve(dialog.returnValue==="restore");},{once:true});
    dialog.showModal();
  });
}
async function applyPrepared(flow,preview){
  const page=state.page,root=preview.plan.installation_root;
  const args={preview_id:preview.preview_id};
  if(preview.plan.modified_files?.length&&!state.preferences.restore_modified_on_repair){
    if(!await confirmRestoration(preview.plan)||flow.preview!==preview||currentFlow()!==flow||selected()?.root!==root||server()||busyJob())return;
    args.restore_modified=preview.preview_id;
  }
  const result=await run("apply",args);
  if(flow.preview===preview)flow.preview=null;
  const item=result.installation;
  if(result.status!=="succeeded"||!item)throw new Error("Installation could not be verified. Check Activity before starting WanGP.");
  state.versions=[];state.storage=null;state.retention=null;
  if(state.page===page&&currentFlow()===flow){state.page="overview";state.scrollPositions.set("overview",0);}
  const start=preview.startAfter&&item.root===root&&item.root===selected()?.root&&!item.pending_operation&&item.release===preview.plan.target_release_id;
  if(start)launchWanGP(item);
  const cleanup=result.cleanup,warning=result.cleanup_warning;
  const message=preview.plan.operation==="repair"?"Repair completed."+(preview.needs_repair?" You can retry the update now.":"")+(preview.plan.backup_directory?" Local edits saved in "+preview.plan.backup_directory:""):start?"WanGP was updated. Starting…":"Installation changes completed. The installed version is ready to launch.";
  notify(message+(warning?" Automatic cleanup did not finish. "+warning:cleanup?" Removed "+cleanup.versions_removed+" older rollback point"+(cleanup.versions_removed===1?".":"s."):""),warning?"error":"success");
  if(state.page==="overview"){
    if(!state.latest||preview.plan.operation==="install")autoCheckWanGP();
    await refreshInspection();
  }
}
async function prepareLatest(startAfter){
  const item=selected(),news=updatesFor(item),page=state.page;
  if(state.preparing||!news.available||!canMaintain(item)||server()||busyJob()||item.pending_operation)return;
  // Keep the advertised commit fixed. Advanced source, downgrade and environment
  // selections belong to a separate manual workflow.
  const source={repository:OFFICIAL_REPOSITORY,commit:news.latest.commit};
  const stillHere=()=>state.page===page&&selected()?.root===item.root&&!server();
  state.preparing=true;state.message=null;render();
  try{
    const [catalog,hardware]=await Promise.all([run("catalog",source),ensureHardware()]);
    if(!stillHere())return;
    const gpu=hardware.devices.find(device=>catalog.profiles[device.profile]?.platforms.includes(hardware.platform));
    if(!gpu)throw new Error("No supported GPU was found. Check your hardware under Update WanGP.");
    const preview=await run("preview",{...source,operation:"update",root:item.root,python:item.python,
      environment:"auto",device:gpu.id,profile:gpu.profile,extras:true});
    if(!stillHere())return;
    const plan=preview.plan;
    if(preview.needs_repair&&plan.operation==="repair"&&plan.installation_root===item.root){
      selectFlow("maintenance");
      state.preview=preview;state.page="maintenance";state.scrollPositions.set("maintenance",0);
      return;
    }
    if(plan.operation!=="update"||plan.installation_root!==item.root||!plan.target_release_id.endsWith("-"+source.commit.slice(0,12)))
      throw new Error("The prepared update does not match the selected installation and build. Check for updates again.");
    preview.startAfter=startAfter;
    selectFlow("maintenance");
    const flow=currentFlow();
    flow.preview=null;
    const sourceOnly=plan.reuse_environment&&!plan.kernel_changes?.length&&news.installed&&
      plan.previous_release_id===item.release&&item.ownership!=="external";
    if(startAfter&&sourceOnly){
      await applyPrepared(flow,preview);
    }else{
      flow.preview=preview;state.page="maintenance";state.scrollPositions.set("maintenance",0);
      if(startAfter)await history();
    }
  }finally{state.preparing=false;render();}
}
async function prepareUpdate(){
  state.message=null;state.preview=null;
  const flow=currentFlow();
  const args={...state.form,...sourceArgs(),root:state.page==="maintenance"?selected().root:state.form.root,python:state.page==="maintenance"?selected().python:null,operation:state.page==="maintenance"?state.form.operation:"install",environment:state.page==="maintenance"?state.form.environment:"auto"};
  flow.preview=await run("preview",args);render();
}
function inferProfile(){
  const profiles=state.catalog?.profiles||{},devices=state.hardware?.devices||[];
  const supported=device=>profiles[device.profile]?.platforms.includes(state.hardware.platform);
  if(profiles.Demo){state.form.profile="Demo";state.form.device="";return;}
  const gpu=devices.find(x=>x.id===state.form.device)||devices.find(supported)||devices[0];
  state.form.device=gpu?.id||"";state.form.profile=gpu&&supported(gpu)?gpu.profile:"";
}
async function loadSources(refresh=false,older=false){
  const flow=currentFlow(),remote=flow.remote,repository=remote.repository,page=older?remote.page+1:1;
  await state.latestCheck;  // both write the same catalog cache: Windows refuses a file replaced while another process replaces it
  const result=await run("sources",{repository,refresh,page,catalog_id:older?remote.catalog_id:null});
  if(repository!==remote.repository)return;
  if(older){
    const seen=new Set(remote.choices.map(x=>x.commit));
    remote.choices.push(...result.versions.filter(x=>!seen.has(x.commit)));
  }else{
    remote.choices=result.versions;
    if(!result.versions.some(x=>x.commit===remote.commit))remote.commit=result.versions[0]?.commit||"";
  }
  Object.assign(remote,{page:result.page,has_more:result.has_more,catalog_id:result.catalog_id,origin:result.catalog_origin,stale:result.stale,loaded_repository:repository});
  render();
  if(flow===currentFlow()&&remote.commit&&!older)await readCatalog();
}
async function refreshInspection(){
  const item=selected();if(!item)return;
  const inspection=await run("inspect",{root:item.root,python:item.python});
  if(selected()?.root!==item.root)return;
  state.inspection=inspection;
  const current=state.preferences.installations.find(x=>x.root===item.root);if(current)Object.assign(current,state.inspection);
  render();
}
async function showEnvironments(scan=false){
  const root=selected().root;
  const result=await run("environment_usage",{root,scan});
  if(state.page==="maintenance"&&selected()?.root===root){
    const keys=new Set();
    if(scan&&state.storage)for(const group of result.environments)for(const instance of group.instances){
      if(instance.root===root)for(const use of instance.uses)if(state.storage.keys.has(use.checkpoint))keys.add(use.checkpoint);
    }
    state.storage={...result,keys};
    render();
  }
}
async function previewCleanup(versions,id){
  const storage=state.storage;
  const selection=versions?{checkpoints:[...storage.keys]}:{unused:storage.environments.filter(e=>e.unused&&(!id||e.id===id)).map(e=>e.id)};
  const review=await run("environment_usage",{root:storage.root,selection});
  if(state.storage!==storage)return;
  Object.assign(storage,{review,selection});
  currentFlow().removeCheckpoint=null;
  render();
  document.getElementById("cleanup-review")?.focus();
}
async function confirmCleanup(){
  const {root,selection,review}=state.storage;
  state.preview=null;state.storage=null;
  try{
    const result=await run("remove_version",{root,selection,confirmation:review.confirmation});
    if(selected()?.root===root)notify("Removed "+result.versions_removed+" saved version"+(result.versions_removed===1?"":"s")+" and "+result.environments_removed+" environment"+(result.environments_removed===1?"":"s")+".");
  }finally{
    if(selected()?.root===root&&state.page==="maintenance"){
      await history();
      if(!state.versions.some(v=>v.removing))await showEnvironments();
    }
  }
}
async function history(){
  if(!canMaintain(selected())||server())return;
  const root=selected().root,result=await run("versions",{root,maintenance:selected().maintenance||null});
  if(selected()?.root===root){
    state.versions=result.versions;
    selected().rollback_count=state.versions.filter(v=>!v.current&&!v.removing).length;
    state.retention={generation:result.generation,keep:result.keep,enabled:result.keep!=null,count:String(result.keep??3)};
    render();
  }
}
async function changeRetention(args){
  const root=selected().root,generation=state.retention.generation;
  await run("set_retention",{root,generation,...args});
  if(selected()?.root!==root)return;
  const flow=state.flows.get("maintenance:"+root);
  flow.preview=null;flow.removeCheckpoint=null;state.storage=null;
  await history();
  notify(args.checkpoint?(args.pinned?"Version pinned.":"Version unpinned."):"Rollback settings saved for this installation.");
}
async function navigate(page){
  state.forgetRoot=null;state.diskReview=null;state.disk=null;
  state.page=page;state.registerView=false;state.message=null;state.storage=null;selectFlow(page);
  if(state.catalog&&["install","maintenance"].includes(page))inferProfile();
  render();
  if(["install","maintenance"].includes(page))ensureHardware().catch(error=>notify(error.message,"error"));
  if(page==="maintenance"){
    autoCheckWanGP();
    await Promise.all([refreshInspection(),history()]);
  }
  if(state.page!==page)return;
  if((page==="install"||page==="maintenance"&&state.panels.get(panelKey("advanced")))&&!busyJob()){
    if(usingRemote()&&!state.catalog)await loadSources();
    else if(!usingRemote()&&state.form.source&&!state.catalog)await readCatalog();
  }
  if(page==="overview"){
    if(!state.checkedAt||Date.now()-state.checkedAt>300000)autoCheckWanGP();
    await refreshInspection();
  }
  if(page==="diagnostics"){await ensureHardware();await refreshInspection();}
}
document.addEventListener("input",event=>{
  const {group,key}=event.target.dataset;
  if(group&&key){
    state[group][key]=event.target.type==="checkbox"?event.target.checked:event.target.value;
    if(group==="retention"){
      const save=document.getElementById("save-retention");
      if(save)save.disabled=false;
    }
    if(group==="registration"&&key==="root"){state.registration.python="";state.detected={environments:[],loading:false,error:null};}
    if(group==="form"||group==="remote")state.preview=null;
    if((group==="form"&&key==="source")||group==="remote"&&["kind","commit","repository"].includes(key))state.catalog=null;
    if(group==="remote"&&key==="repository"){state.remote.choices=[];state.remote.commit="";state.remote.loaded_repository=null;}
    if(["preferencesDraft","launchDraft","authenticationDraft"].includes(group))updatePreferenceStatus();
  }
});
document.addEventListener("change",async event=>{
  try{
    if(event.target.id==="language"){window.wangpI18n.set(event.target.value);render();}
    else if(event.target.id==="installation-picker"){await invoke("select_installation",{root:event.target.value});state.preferences.selected=event.target.value;state.inspection=null;state.versions=[];state.retention=null;await navigate(state.page);}
    else if(event.target.dataset.versionKey&&state.storage){
      const {keys}=state.storage;
      if(event.target.checked)keys.add(event.target.dataset.versionKey);else keys.delete(event.target.dataset.versionKey);
      render();
    }
    else if(event.target.id==="log-picker"){state.selectedLog=event.target.value;render();}
    else if(["conda-environment","local-environment"].includes(event.target.id)){state.registration.python=event.target.value;render();}
    else if(event.target.dataset.group==="registration"&&event.target.dataset.key==="root")await detectInstallation();
    else if(event.target.dataset.group==="remote"){
      if(event.target.dataset.key==="manual"&&!state.remote.manual){Object.assign(state.remote,{kind:"github",repository:OFFICIAL_REPOSITORY,commit:"",choices:[],loaded_repository:null});state.catalog=null;}
      render();
      if(usingRemote()&&event.target.dataset.key==="commit")await readCatalog();
      else if(usingRemote()&&["kind","manual"].includes(event.target.dataset.key)&&!state.catalog)await loadSources();
      else if(!usingRemote()&&state.form.source)await readCatalog();
    }
    else if(event.target.dataset.key==="device"){inferProfile();state.preview=null;render();}
    // Replacing a button on mouse-down loses the click that blurred the field.
    else if(event.target.id==="keep-count"||state.page==="preferences"&&["text","number","password"].includes(event.target.type))return;
    else if(event.target.dataset.group)render();
  }catch(error){notify(error.message||String(error),"error");}
});
document.addEventListener("click",async event=>{
  const el=event.target.closest("[data-action]");if(!el||el.disabled)return;
  const action=el.dataset.action;
  try{
    if(action==="navigate")await navigate(el.dataset.page);
    else if(action==="forget"){state.diskReview=null;state.forgetRoot=el.dataset.root;render();}
    else if(action==="cancel-forget"){state.forgetRoot=null;render();}
    else if(action==="confirm-forget")await forgetInstallation(el.dataset.root);
    else if(action==="scan-storage")await scanStorage();
    else if(action==="review-storage"){state.forgetRoot=null;state.diskReview=el.dataset.category;render();}
    else if(action==="cancel-storage"){state.diskReview=null;render();}
    else if(action==="clean-storage"&&state.diskReview===el.dataset.category)await scanStorage(el.dataset.category);
    else if(action==="toggle-theme"){
      const theme=document.documentElement.dataset.theme==="dark"?"light":"dark";
      state.savingPreferences=true;
      render();
      try{
        await invoke("set_manager_theme",{theme});
        state.preferences.theme=theme;
        if(state.preferencesDraft)state.preferencesDraft.theme=theme;
      }finally{state.savingPreferences=false;render();}
    }
    else if(action==="dismiss"){state.message=null;render();}
    else if(action==="register-view"){state.page="install";selectFlow("install");state.registerView=true;render();if(!state.conda.loaded)await loadCondaEnvironments();}
    else if(action==="refresh-conda")await loadCondaEnvironments();
    else if(action==="detect-installation")await detectInstallation();
    else if(action==="manager-update"){await checkManager();if(!state.managerUpdate)notify("Unable to check for Manager updates. Try again later.","error");}
    else if(action==="view-manager-update"){
      await navigate("preferences");
      document.querySelector('[data-action="manager-download"]')?.closest("section")?.scrollIntoView({block:"center"});
    }
    else if(action==="check-updates")await checkWanGP();
    else if(action==="view-history"){
      await navigate("maintenance");
      document.getElementById("saved-versions")?.scrollIntoView({block:"start"});
    }
    else if(action==="manager-download")await invoke("open_manager_download");
    else if(action==="wangp-notes")await invoke("open_wangp_notes");
    // WanGP asks for the star itself; the next launch tells it the project page was opened here.
    else if(action==="github-star"){state.preferences=await invoke("github_star");render();}
    else if(action==="new-view"){state.registerView=false;render();}
    else if(action==="browse"){
      const value=await invoke("pick_path",{kind:el.dataset.kind});
      if(value){state[el.dataset.group][el.dataset.key]=value;if(el.dataset.group==="form"||el.dataset.group==="registration")state.preview=null;render();if(el.dataset.group==="form"&&el.dataset.key==="source")await readCatalog();if(el.dataset.group==="registration"&&el.dataset.key==="root")await detectInstallation();}
    }
    else if(action==="catalog")await readCatalog();
    else if(action==="sources")await loadSources(true);
    else if(action==="older-sources")await loadSources(false,true);
    else if(action==="register"){await run("register",{...state.registration});if(state.page==="install"&&state.registerView){state.registerView=false;state.page="overview";checkWanGP();}notify("Installation added. Its source and packages were left unchanged.");}
    else if(action==="demo"){
      state.demo=await run("demo");selectFlow("install");Object.assign(state.remote,{manual:true,kind:"local"});Object.assign(state.form,{source:state.demo.releases[0].path,root:state.demo.root,profile:"Demo",device:"",extras:true,operation:"install"});
      state.page="install";state.registerView=false;state.preview=null;await readCatalog();notify("Test source ready. Choose Prepare installation, then Install test installation to try the sample workflow.");
    }
    else if(action==="demo-version"){state.form.source=el.dataset.source;state.preview=null;await readCatalog();}
    else if(action==="repair-source"){
      const flow=currentFlow();
      const preview=await run("preview",{root:selected().root,operation:"repair",source_only:true});
      if(preview.plan.changes.length){flow.preview=preview;render();}
      else notify("All installed WanGP files match the cached version.");
    }
    else if(action==="preview")await prepareUpdate();
    else if(action==="prepare-latest"||action==="update-start")await prepareLatest(action==="update-start");
    else if(action==="apply")await applyPrepared(currentFlow(),state.preview);
    else if(action==="toggle-progress"){state.progressExpanded=!state.progressExpanded;render();}
    else if(action==="discard-preview"){state.preview=null;render();}
    else if(action==="versions"){state.storage=null;await history();}
    else if(action==="pin-version")await changeRetention({checkpoint:el.dataset.checkpoint,pinned:el.dataset.pin==="true"});
    else if(action==="save-retention"){
      const keep=state.retention.enabled?Number(state.retention.count):null;
      if(keep!==null&&(!Number.isSafeInteger(keep)||keep<1))throw new Error("Keep at least one previous version.");
      await changeRetention({keep});
    }
    else if(action==="environments"||action==="scan-environments"){state.message=null;await showEnvironments(action==="scan-environments");}
    else if(action==="hide-environments"){state.storage=null;render();}
    else if(action==="review-versions"||action==="review-unused")await previewCleanup(action==="review-versions",el.dataset.envId);
    else if(action==="cancel-cleanup"){state.storage.review=null;render();}
    else if(action==="confirm-cleanup")await confirmCleanup();
    else if(action==="confirm-removal"){if(state.storage)state.storage.review=null;currentFlow().removeCheckpoint=el.dataset.checkpoint;render();}
    else if(action==="cancel-removal"){currentFlow().removeCheckpoint=null;render();}
    else if(action==="remove-version"){
      const root=selected().root,flow=currentFlow();
      flow.preview=null;flow.removeCheckpoint=null;state.storage=null;
      try{
        const result=await run("remove_version",{root,checkpoint:el.dataset.checkpoint});
        if(selected()?.root===root)notify(result.environment_removed?"Saved version and unused environment removed.":"Saved version removed. Its environment was kept.");
      }finally{if(selected()?.root===root)await history();}
    }
    else if(action==="rollback"){const flow=currentFlow();flow.preview=await run("preview",{root:selected().root,operation:"rollback",checkpoint:el.dataset.checkpoint,restore_kernels:el.dataset.keep!=="true"});render();}
    else if(action==="recover"){
      const result=await run("recover",{root:selected().root});await refreshInspection();
      notify(result.status==="failed"?"Recovery completed. The interrupted operation was not applied.":"Installation recovery completed.");
    }
    else if(action==="start")launchWanGP(selected());
    else if(action==="stop"){state.message=null;await invoke("cancel_job",{id:server().id});}
    else if(action==="open-app"||action==="open-browser")await invoke("open_server",{id:server().id,presentation:action==="open-app"?"app":"browser"});
    else if(action==="toggle-console")await setConsoleExpanded(!state.consoleExpanded);
    else if(action==="minimize-manager")await window.__TAURI__.window.getCurrentWindow().minimize();
    else if(action==="copy-console"||action==="save-console"){
      const text=jobLog(state.jobs.get(el.dataset.id)),save=action==="save-console";
      const path=await invoke("console_text",{text,save});
      if(!save)notify("Console copied. Paste it wherever you need it.");
      else if(path)notify("Console saved: "+path);
    }
    else if(action==="cancel"){await invoke("cancel_job",{id:el.dataset.id});notify("Cancellation requested. Manager is stopping its owned processes.");}
    else if(action==="refresh-diagnostics"||action==="refresh-hardware"){const previousProfile=state.form.profile;state.hardware=await run("hardware");inferProfile();if(previousProfile!==state.form.profile)state.preview=null;if(action==="refresh-diagnostics")await refreshInspection();render();}
    else if(action==="discard-preferences"){state.launchDraft=null;state.preferencesDraft=null;state.authenticationDraft.password="";state.message=null;render();}
    else if(action==="save-launch-options"){
      const port=Number(state.preferencesDraft.port);
      if(!Number.isInteger(port)||port<1024||port>65535)throw new Error("Choose a port between 1024 and 65535.");
      state.savingPreferences=true;render();
      try{
        const kernels=state.preferencesDraft.update_kernel_wheels;
        const kernelPolicyChanged=kernels!==(state.preferences.update_kernel_wheels??true);
        const draft=state.preferencesDraft;
        state.preferences=await invoke("set_launch_options",{options:{...state.launchDraft},password:state.authenticationDraft.password||null,port,
          appWithoutGpu:!!draft.app_without_gpu,appWindowMode:draft.app_window_mode,updateKernelWheels:kernels,restoreModifiedOnRepair:!!draft.restore_modified_on_repair,
          theme:draft.theme,themeInBrowser:draft.theme_in_browser,checkUpdatesOnStartup:draft.check_updates_on_startup});
        if(kernelPolicyChanged)for(const flow of state.flows.values())if(flow.preview?.plan?.operation==="update")flow.preview=null;
        state.authenticationDraft.password="";state.launchDraft=savedLaunchOptions();state.preferencesDraft=savedAppPreferences();
        notify("Preferences saved.");
      }finally{state.savingPreferences=false;render();}
    }
    else if(action==="export"){const path=await invoke("export_diagnostics");if(path)notify("Diagnostic report saved: "+path);}
    else if(action==="keep-open")document.querySelector("#close-dialog").close();
    else if(action==="exit"){el.disabled=true;el.textContent="Stopping…";await invoke("stop_and_exit");}
  }catch(error){notify(error.message==="cancelled"?"Operation cancelled.":error.message||String(error),error.message==="cancelled"?"":"error");}
});
document.addEventListener("keydown",event=>{
  if(event.key==="Escape"&&state.consoleExpanded){event.preventDefault();setConsoleExpanded(false).catch(error=>notify(error.message||String(error),"error"));}
});
await listen("manager:job",({payload:{id,action,event}})=>{
  let job=state.jobs.get(id);if(!job){job={id,action,done:false,events:[],args:{}};state.jobs.set(id,job);}
  job.events.push(event);if(job.events.length>250)job.events.shift();
  if(event.type==="server_ready"){job.server_url=event.url;state.panels.set(panelKey("logs",job.args?.root),false);render();}
  if(event.type==="server_starting"){job.server_url=null;state.panels.set(panelKey("logs",job.args?.root),true);render();}
  if(event.type==="server_stopping"){job.server_url=null;job.stopping=true;render();}
  if(event.type==="finished"){
    job.done=true;job.result=event.result;job.server_url=null;
    if(action==="launch"&&event.result?.status==="stopped")state.message={text:"Server stopped.",type:"success"};
    const pending=state.pending.get(id);state.pending.delete(id);
    if(pending){if(event.result?.error||["failed","cancelled","recovery_required"].includes(event.result?.status))pending.reject(new Error(event.result.error?.message||event.result.status));else pending.resolve(event.result);}
    if(!backgroundJob(action))render();
  }else{
    updateOperationProgress();
    if(state.page==="activity"&&(!state.selectedLog||state.selectedLog===id)){const log=document.querySelector("#live-log");if(log){const bottom=log.scrollTop+log.clientHeight>=log.scrollHeight-30;log.textContent=jobLog(job);if(bottom)log.scrollTop=log.scrollHeight;}}
    if(state.page==="overview"&&action==="launch"&&job.args?.root===selected()?.root){const log=document.querySelector("#server-log");if(log){const bottom=log.scrollTop+log.clientHeight>=log.scrollHeight-30;log.textContent=jobLog(job);if(bottom)log.scrollTop=log.scrollHeight;}}
  }
});
await listen("manager:registry",({payload})=>{
  if(payload.selected!==state.preferences.selected){state.inspection=null;state.versions=[];state.retention=null;}
  state.preferences=payload;state.storage=null;state.disk=null;state.diskReview=null;state.forgetRoot=null;render();
});
await listen("manager:close-requested",()=>document.querySelector("#close-dialog").showModal());
systemDark?.addEventListener("change",()=>{
  if(state.preferences.theme==="system"||!state.preferences.theme)render();
});
try{
  const initial=await invoke("get_state");Object.assign(state,initial);state.jobs=new Map(initial.jobs.map(x=>[x.id,x]));state.form.root=initial.default_installation;render();
  if(state.runtime_pending){
    state.runtimeCheck=invoke("wait_for_runtime").catch(error=>{state.runtime_error=error.message||String(error);}).finally(()=>{state.runtime_pending=false;render();});
    await state.runtimeCheck;
  }
  if(!state.runtime_error&&!selected())ensureHardware().catch(error=>notify(error.message,"error"));
  if(!state.runtime_error){
    autoCheckWanGP();
    if(automaticChecks())checkManager();
  }
  if(!state.runtime_error&&selected())refreshInspection().catch(error=>notify(error.message,"error"));
  if(!state.runtime_error&&!selected())loadSources().catch(error=>notify(error.message,"error"));
}catch(error){document.querySelector("#app").textContent="Manager could not start: "+(error.message||String(error));}
