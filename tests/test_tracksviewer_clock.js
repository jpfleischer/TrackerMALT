const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/js/tracksviewer.js','utf8');
const NativeDate = Date;

async function clockChecks() {
    for (const offset of [0,300,480,-60]) {
        class BrowserDate extends NativeDate {
            constructor(value) {
                if (typeof value === 'string' && !/(?:Z|[+-]\d{2}:?\d{2})$/i.test(value)) {
                    super(NativeDate.parse(value.replace(' ','T')+'Z')+offset*60000);
                } else super(value);
            }
            static parse(value) {return new BrowserDate(value).getTime();}
            getTimezoneOffset() {return offset;}
            toLocaleString(locale,options) {
                assert.equal(options.timeZone,'UTC','Display the camera clock, not the browser clock');
                return super.toLocaleString(locale,options);
            }
        }
        const base = NativeDate.parse('2025-02-13T08:49:47Z');
        const elements = {
            tvVideo:{options:[],value:'clip',selectedOptions:[{value:'clip',dataset:{recordingStartMs:String(base),firstTimestamp:'2025-02-13 08:49:53.000'}}]},
            tvStartDatetime:{value:'2025-02-13T08:49:47'},tvEndDatetime:{value:''},tvWindowSeconds:{value:'60'},
            tvIntersectionId:{value:'6'},tvApproachId:{value:'East_Bound'},tvVehicleClass:{value:'7'},
        };
        let tick,clock=0;
        const video = {currentTime:0,paused:true,play(){this.paused=false;return Promise.resolve();},pause(){this.paused=true;}};
        const context=vm.createContext({eventOpenVersion:0,URLSearchParams,fetchJson:async()=>({available:false,trajectory:null}),Date:BrowserDate,document:{getElementById:id=>elements[id]},
            performance:{now:()=>clock},playing:false,activeVideoClockOrigin:null,
            videoPlayer:video,tvPlayButton:{},tvPauseButton:{},tvPlaybackSpeed:{value:'2'},tvTimeline:{},
            allTimes:[1000,1067,1133,1200,1267,1333,1400,1467,1533,1600],currentIdx:0,TICK_MS:40,
            drawTracks(){},updateSelectedTrackPanel(){},renderTrackTable(){},renderEvents(){},
            showMessage(){},
            setInterval(fn){tick=fn;return 1;},clearInterval(){},loadVideosForIntersection:async()=>{},
        });
        function load(name) {
            const asyncStart=source.indexOf('async function '+name+'(');
            const start=asyncStart>=0?asyncStart:source.indexOf('function '+name+'(');
            assert.ok(start>=0);
            vm.runInContext(source.slice(start,source.indexOf('\n}',start)+2),context);
        }
        for(const name of ['recordingTimestamp','formatRecordingTime','toDatetimeInput','syncWindowEnd',
            'eventTimestamp','eventStartTimestamp','playbackTimestamp','syncMapToVideo','startPlayback','stopPlayback','displayVideoName','openEvent'])load(name);
        assert.equal(context.recordingTimestamp('2025-02-13 08:49:47.000'),base);
        assert.equal(context.toDatetimeInput(base),'2025-02-13T08:49:47');
        assert.equal(context.recordingTimestamp('invalid'),null);
        context.syncWindowEnd();
        assert.equal(elements.tvEndDatetime.value,'2025-02-13T08:50:47');
        context.formatRecordingTime(base);
        const event={intersection_id:'6',approach_id:'East_Bound',video:'clip',track_id:12,
            t_start:8,event_ts:'2025-02-13 08:49:55.267'};
        assert.equal(context.eventTimestamp(event),base+8267);
        assert.equal(context.eventStartTimestamp(event),base+8000,'Use video origin despite late first detection');

        context.activeVideoClockOrigin=1000;
        context.startPlayback();
        assert.equal(video.playbackRate,2);
        video.currentTime=.08;clock=2000;tick();
        assert.equal(context.currentIdx,1,'Use video time rather than elapsed browser time');
        assert.equal(context.playbackTimestamp(),1080);
        clock=4000;tick();
        assert.equal(context.currentIdx,1,'Buffering must not move the map ahead');
        video.currentTime=.02;tick();
        assert.equal(context.currentIdx,0,'Backward seeking must move the map backward');
        context.stopPlayback();assert.equal(video.paused,true);
        context.activeVideoClockOrigin=null;

        event.event_ts='2025-02-13 08:49:56.267';
        context.brakingEvents=[event];context.selectedEventIndex=-1;
        context.allTimes=[base+6000,base+6500,base+7000,base+7500,base+8000];
        context.loadTracks=async()=>true;
        let started=0,callback,seek;
        context.startPlayback=()=>{started++;};
        context.openProcessedVideo=(name,seconds,autoplay,ready)=>{seek=seconds;callback=ready;};
        await context.openEvent(0);
        assert.equal(elements.tvStartDatetime.value,'2025-02-13T08:49:47','Opening an in-window event must preserve the trajectory start');
        assert.equal(elements.tvWindowSeconds.value,'60','Opening an event must preserve the window length');
        assert.equal(seek,6.5);
        assert.equal(context.currentIdx,1);
        assert.equal(started,0,'Map playback must wait until video playback starts');
        assert.equal(elements.tvVehicleClass.value,'','Event review must include its vehicle');
        callback();assert.equal(started,1);assert.equal(context.activeVideoClockOrigin,base);
        context.loadTracks=async()=>false;
        context.openProcessedVideo=(name,seconds,autoplay)=>{assert.ok(!autoplay,'Failed trajectory loading may buffer video but must not start event playback');};
        await context.openEvent(0);
    }
    console.log('PASS: recording clock, true video origin, buffering, seeks and event playback alignment');
}
clockChecks().catch(error=>{console.error(error);process.exitCode=1;});
