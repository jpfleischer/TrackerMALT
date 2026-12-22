// Run with Node: node tests/test_tracksviewer_selection.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js', 'utf8');
const elements = {
    tvIntersectionId: {value: '6'},
    tvApproachId: {value: '', appendChild() {}},
    tvVideo: {selectedOptions: [{value: 'video', dataset: {approachId: 'East_Bound'}}]},
    tvEventMessage: {},
};
const context = vm.createContext({
    videosLoadVersion:0, approachesLoadVersion:0, eventsLoadVersion:0, eventOpenVersion:0, tracksAbortController:null, AbortController, URLSearchParams,
    document: {getElementById: id => elements[id], createElement: () => ({})},
    fetchJson: async () => [{approach_id: 'East_Bound'}],
    stopPlayback() {}, activeVideoClockOrigin:null,
    clearTracks() { context.videoPlayer.dataset.highlightEventKey = ""; },
    videoPlayer:{dataset:{highlightEventKey:"video::12"}}, drawSelectedVideoVehicle(){},
    showMessage: () => {},
});
function loadFunction(name) {
    const start = source.indexOf('async function ' + name + '(') >= 0
        ? source.indexOf('async function ' + name + '(') : source.indexOf('function ' + name + '(');
    assert.ok(start >= 0);
    vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
}
loadFunction('loadApproachesForIntersection');
loadFunction('selectVideoApproach');
(async () => {
    await context.loadApproachesForIntersection();
    assert.equal(elements.tvApproachId.value, 'East_Bound', 'Select a sole non-default approach');
    elements.tvApproachId.value = '';
    context.selectVideoApproach();
    assert.equal(elements.tvApproachId.value, 'East_Bound', 'Resolve All approaches from the selected video');
    elements.tvVideo.selectedOptions = [{value: '', dataset: {}}];
    elements.tvApproachId.value = 'Other';
    context.selectVideoApproach();
    assert.equal(elements.tvApproachId.value, 'Other', 'All videos must preserve the selected approach');
    // A selected video must get past Load Trajectories' approach validation.
    elements.tvVideo.value = 'video';
    elements.tvVideo.selectedOptions = [{value: 'video', dataset: {approachId: 'East_Bound'}}];
    elements.tvApproachId.value = '';
    for (const id of ['tvStartDatetime', 'tvEndDatetime', 'tvVehicleClass']) elements[id] = {value: ''};
    let requestedApproach;
    Object.assign(context, {
        syncWindowEnd() {}, tvLoadTracksButton: {}, tvLoadMessage: {},
        loadOrthophoto: async (intersection, approach) => {
            assert.equal(intersection, '6');
            requestedApproach = approach;
            return false; // Stop after checking the request, without loading images.
        },
    });
    loadFunction('loadTracks');
    await context.loadTracks();
    assert.equal(requestedApproach, 'East_Bound', 'Load trajectories must resolve the video approach');
    assert.equal(context.videoPlayer.dataset.highlightEventKey, '', 'Loading trajectories clears the event-only overlay');
    console.log('PASS: sole approach, video selection, All videos behavior, and trajectory loading');
})().catch(error => { console.error(error); process.exitCode = 1; });
