const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.env.LOADING_BEFORE?'validation/performance-improvements-2026-10-22/before/tracksviewer.js':'static/js/tracksviewer.js','utf8');
let revision='a',previewCalls=0,metadataCalls=0,geometryCalls=0,decodes=0;
const c=vm.createContext({orthoPreviewCache:null,AbortController,canvas:{style:{}},placeholder:{style:{}},tvLoadMessage:{},document:{getElementById:()=>({})},drawTracks(){},showMessage(){},
 window:{URL:{createObjectURL:()=>String(previewCalls),revokeObjectURL(){}}},Image:class{constructor(){decodes++;this.naturalWidth=50;this.naturalHeight=50;}set src(value){queueMicrotask(()=>this.onload());}},
 fetchJson:async()=>({revision,path:'map.tif',metadata_url:'/meta',preview_url:'/preview',filename:'map'}),
 fetch:async url=>{if(url==='/meta')metadataCalls++;else if(url==='/preview')previewCalls++;else geometryCalls++;return {ok:true,json:async()=>url==='/meta'?{width:100,height:100,transform_m:[1,0,0,0,-1,100],crs:'EPSG:1'}:{crs:'EPSG:1',change:geometryCalls},blob:async()=>({})};}});
const i=source.indexOf('async function loadOrthophoto(');vm.runInContext(source.slice(i,source.indexOf('\n}',i)+2),c);
(async()=>{
 for(let n=0;n<2;n++)assert.equal(await c.loadOrthophoto('6','East',new AbortController().signal),true);
 assert.equal(previewCalls,1,'An unchanged map is downloaded once');assert.equal(decodes,1);assert.equal(metadataCalls,2);assert.equal(geometryCalls,2);assert.equal(c.viewerGeometry.change,2,'Geometry must remain fresh when an image is reused');
 revision='b';assert.equal(await c.loadOrthophoto('6','East',new AbortController().signal),true);assert.equal(previewCalls,2,'Replacing the file invalidates the preview');
 assert.equal(await c.loadOrthophoto('6','Other',new AbortController().signal),true);assert.equal(previewCalls,3,'Approach changes cannot reuse another view');
 console.log('PASS: bounded decoded-preview reuse, fresh metadata/geometry, file-revision and approach invalidation');
})().catch(e=>{console.error(e);process.exitCode=1;});
