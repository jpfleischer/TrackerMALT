const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[2]||'static/js/analysis.js','utf8');
const row=(status,name)=>[['job',{status,filename:name,intersection_id:'6'}]];
function setup(){
 const container={innerHTML:''},requests=[];
 const c=vm.createContext({jobsLoadVersion:0,document:{getElementById:()=>container},
  escapeHtml:v=>String(v??'').replaceAll('<','&lt;'),statusBadge:s=>s,jobControls:()=>'',jobProgress:()=>'',fetchJson:()=>new Promise((resolve,reject)=>requests.push({resolve,reject}))});
 const i=source.indexOf('async function loadJobs(');
 vm.runInContext(source.slice(i,source.indexOf('\n}',i)+2),c);
 return {c,container,requests};
}
(async()=>{
 for(const late of ['old-status','empty','error']){
  const {c,container,requests}=setup();
  const old=c.loadJobs(),current=c.loadJobs();
  requests[1].resolve(row('done','completed.mp4'));await current;
  const latest=container.innerHTML;
  if(late==='error')requests[0].reject(Error('old offline error'));
  else requests[0].resolve(late==='empty'?[]:row('processing','processing.mp4'));
  await old;
  assert.equal(container.innerHTML,latest,'Late '+late+' response must not overwrite the current job list');
  assert.match(container.innerHTML,/Done \(1\)/);assert.doesNotMatch(container.innerHTML,/old offline error|processing.mp4/);
 }
 {
  const {c,container,requests}=setup();const p=c.loadJobs();requests[0].reject(Error('<current offline>'));await p;
  assert.match(container.innerHTML,/&lt;current offline>/);
 }
 {
  const {c,container,requests}=setup();const p=c.loadJobs();
  requests[0].resolve([['job',{status:'done',filename:'traffic.mp4',intersection_id:'6',reported_start_time:'2025-02-13 05:50:34'}]]);
  await p;
  assert.match(container.innerHTML,/Video start/);
  assert.match(container.innerHTML,/2025-02-13<br>05:50:34/);
 }
 console.log('PASS: job refresh discards stale statuses, empty lists and errors while retaining current failures.');
})().catch(e=>{console.error(e);process.exitCode=1;});
