const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const script = process.env.MONITOR_SCRIPT || 'static/js/system.js';
const elements = new Map(), handlers = {}, intervals = [];
function element(id) {
    if (!elements.has(id)) {
        const classes = new Set();
        elements.set(id, {textContent:'',innerHTML:'',className:'',disabled:false,hidden:false,children:[],
            classList:{toggle(name,on){on ? classes.add(name) : classes.delete(name);},contains:name=>classes.has(name)},
            addEventListener(name,fn){this[name]=fn;},replaceChildren(...nodes){this.children=nodes;}});
    }
    return elements.get(id);
}
const healthy = {
    status:'healthy',checked_at:'2026-10-19T16:00:00Z',api_uptime_seconds:90,response_ms:12,
    services:{api:{status:'available'},rabbitmq:{status:'connected',host:'queue'},
        clickhouse:{status:'connected',host:'db',port:8123,database:'tracks',response_ms:5,trajectory_rows:1234,videos:23,intersections:1,latest_timestamp:'2026-10-19 12:00:00'},
        worker:{status:'connected',consumers:2,active_jobs:[]}},
    queues:{input:{name:'videos',messages:0,consumers:2},logs:{name:'logs'}},
    jobs:{total:23,done:23,queued:0,processing:0,cancelling:0,cancelled:0,failed:0,rejected:0},
    storage:{status:'healthy',free_bytes:1024**3,total_bytes:2*1024**3,used_bytes:1024**3,used_percent:50,uploaded_files:23,result_files:46,orthophoto_files:1},
    configuration:{registered_intersections:1,calibrated_intersections:1,geometry_intersections:1},
};
const warning = structuredClone(healthy);warning.status='degraded';warning.storage.status='warning';warning.storage.used_percent=89;
let response = process.env.MONITOR_WARNING_ONLY ? warning : healthy, calls=0;
const context=vm.createContext({document:{hidden:false,getElementById:element,createElement:()=>({textContent:'',innerHTML:'',className:''}),addEventListener(name,fn){handlers[name]=fn;}},
    window:{setInterval(fn,ms){intervals.push({fn,ms});}},
    fetchJson:async()=>{calls++;if(response instanceof Error)throw response;return response;},
    showMessage(el,text,type){el.textContent=text;el.className=type;}});
vm.runInContext(fs.readFileSync(script,'utf8'),context);
async function check() {
    await new Promise(setImmediate);
    assert.equal(element('apiUptime').textContent,'1m');
    assert.doesNotMatch(fs.readFileSync('static/pages/system.html','utf8'), /id="(?:overallStatus|systemMessage|technicalIssues)"/);
    assert.equal(element('queueSummary').textContent,'0 waiting');
    assert.equal(element('inputQueueMessages').textContent,'0');
    assert.equal(element('workerConsumers').textContent,'2');
    assert.equal(element('sessionJobs').textContent,'23');
    assert.equal(element('storageFree').textContent,'1.0 GB');
    assert.equal(element('refreshSystemButton').disabled,false);
    response=warning;await context.checkSystem();
    assert.match(element('storageUsage').textContent,/89%/);
    response=structuredClone(warning);response.storage.status='critical';response.storage.used_percent=97;
    await context.checkSystem();
    response=structuredClone(healthy);response.status='degraded';response.services.clickhouse={status:'unavailable',error:'Query timeout'};
    await context.checkSystem();
    assert.equal(element('trajectoryRows').textContent,'—','A failed database check must not display zero observations');
    response=structuredClone(healthy);response.status='degraded';response.services.rabbitmq={status:'unavailable'};response.queues={};response.storage={status:'unavailable'};
    await context.checkSystem();assert.equal(element('queueSummary').textContent,'—');
    assert.equal(element('storageFree').textContent,'—');assert.equal(element('storageUsage').textContent,'Unavailable');
    response=structuredClone(healthy);response.services.worker.active_jobs=[{filename:'<img src=x onerror=alert(1)>.mp4',worker_id:'worker-1',status:'processing'}];response.jobs.processing=1;
    await context.checkSystem();
    assert.match(element('trackerDetails').textContent,/<img/);
    assert.equal(element('trackerDetails').innerHTML,'','Filenames are displayed as text');
    response=new Error('Connection lost');await context.checkSystem();
    assert.equal(element('monitorMain').classList.contains('monitor-stale'),true);
    assert.equal(element('refreshSystemButton').disabled,false);
    response=healthy;await context.checkSystem();
    assert.equal(element('monitorMain').classList.contains('monitor-stale'),false);
    assert.equal(intervals[0].ms,30000);
    const before=calls;context.document.hidden=true;intervals[0].fn();assert.equal(calls,before);
    context.document.hidden=false;handlers.visibilitychange();await new Promise(setImmediate);assert.equal(calls,before+1);
    console.log('Monitor: healthy, disk warning/critical, unavailable values, safe filenames, failed refresh/recovery and visible-tab polling pass.');
}
check().catch(error=>{console.error(error);process.exitCode=1;});
