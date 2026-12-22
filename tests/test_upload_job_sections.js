const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/analysis.js', 'utf8');
const container = {innerHTML: ''};
const context = vm.createContext({
    jobsLoadVersion: 0,
    document: {getElementById: () => container},
    escapeHtml: value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;'),
    statusBadge: status => status,
});
for (const [name, prefix] of [['jobControls', 'function'], ['loadJobs', 'async function']]) {
    const start = source.indexOf(`${prefix} ${name}(`);
    vm.runInContext(source.slice(start, source.indexOf('\n}', start) + 2), context);
}
(async () => {
    const statuses = ['done', 'queued', 'failed', 'processing', 'cancelled', 'cancelling', 'rejected', 'unknown'];
    const jobs = statuses.map((status, index) => [`job-${index}`, {status, filename: `${status}<video>`, intersection_id: '6'}]);
    context.fetchJson = async () => jobs;
    await context.loadJobs();
    const sections = [...container.innerHTML.matchAll(/<section class="job-section">(.*?)<\/section>/gs)].map(match => match[1]);
    assert.equal(sections.length, 4);
    for (const [index, title] of ['Currently processing (2)', 'In queue (1)', 'Done (1)', 'Other jobs (4)'].entries()) assert.ok(sections[index].includes(title));
    for (const [index, expected] of [['processing', 'cancelling'], ['queued'], ['done'], ['failed', 'cancelled', 'rejected', 'unknown']].entries()) {
        for (const status of expected) assert.ok(sections[index].includes(`${status}&lt;video>`));
    }
    assert.equal((container.innerHTML.match(/<tr>\s*<td class="job-id"/g) || []).length, jobs.length);
    assert.match(sections[0], /data-job-action="cancel"/);
    assert.match(sections[0], /Stopping safely/);
    assert.match(sections[2], /data-job-action="recalculate"/);
    assert.match(sections[3], /data-job-action="retry"/);
    jobs[1][1].status = 'processing';
    await context.loadJobs();
    assert.match(container.innerHTML, /Currently processing \(3\)/);
    assert.match(container.innerHTML, /In queue \(0\)/);
    context.fetchJson = async () => [['only', {status: 'done', filename: 'done.mp4'}]];
    await context.loadJobs();
    assert.doesNotMatch(container.innerHTML, /Other jobs/);
    context.fetchJson = async () => [];
    await context.loadJobs();
    assert.match(container.innerHTML, /No videos have been submitted/);
    context.fetchJson = async () => {throw new Error('<offline>');};
    await context.loadJobs();
    assert.match(container.innerHTML, /&lt;offline>/);
    console.log('PASS: upload sections prioritize active jobs, preserve all states and controls, and update on refresh');
})().catch(error => {console.error(error); process.exitCode = 1;});
