const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/analysis.js', 'utf8');
const context = vm.createContext({
    readinessVersion:0, profileLoadVersion:0, intersectionReady:false,
    videoInput:{files:[{name:'hiv00428.mp4'}]}, intersectionInput:{value:'6'}, approachInput:{value:'East_Bound'}, calibrationInput:{value:'first'},
    readinessContainer:{innerHTML:'',classList:{add(){}}}, updateSubmitState(){},
    encodeURIComponent, readinessBadge(){return '';}, showMessage(){}, escapeHtml:s=>s,
});
for (const name of ['checkIntersectionReadiness','loadCalibrationProfiles']) {
    const start=source.indexOf(`async function ${name}(`);
    vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);
}
(async()=>{
    const requests=[];
    context.fetchJson=url=>new Promise(resolve=>requests.push({url,resolve}));
    const old=context.checkIntersectionReadiness();
    context.calibrationInput.value='second';
    const current=context.checkIntersectionReadiness();
    requests[1].resolve({ready:false}); await current;
    requests[0].resolve({ready:true}); await old;
    assert.equal(context.intersectionReady,false,'Old calibration readiness must not enable submission');
    assert.match(requests[1].url,/calibration_tag=second/);
    assert.match(requests[1].url,/video=hiv00428.mp4/);
    const oldProfiles=context.loadCalibrationProfiles();
    context.approachInput.value='another_camera';
    const profiles=context.loadCalibrationProfiles();
    requests[2].resolve({records:[{approach_id:'East_Bound',tag:'wrong'}]}); await oldProfiles;
    requests[3].resolve({records:[{approach_id:'another_camera',tag:'correct'},{approach_id:'East_Bound',tag:'wrong'}]});
    await new Promise(setImmediate);
    requests[4].resolve({ready:true}); await profiles;
    assert.match(context.calibrationInput.innerHTML,/correct/);
    assert.doesNotMatch(context.calibrationInput.innerHTML,/wrong/);
    console.log('PASS: upload profiles and readiness stay with the selected camera');
})().catch(error=>{console.error(error);process.exitCode=1;});
