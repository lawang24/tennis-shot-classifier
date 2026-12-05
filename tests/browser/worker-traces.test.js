import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import {readFile} from 'node:fs/promises';
import {classifyWindow} from '../../model/tennis_rnn/classifier.js';
import {poseFeatures, trackPose} from '../../demo/features/movenet.js';
import {decodeTennisRnnScores as decodeScores} from '../../demo/events/events.js';

const root = new URL('../../', import.meta.url);
const workerSource = await readFile(new URL('demo/pipeline/tennis.worker.js',root),'utf8');
const {weights} = JSON.parse(await readFile(new URL('benchmarks/tennis-rnn/weights.json',root),'utf8'));

function trackedPoses() {
  let crop = null;
  const poses = [];
  const height = [400,390,390,400,400,500,500,610,610,700,680,730,730,870,870,1020,1020];
  for(let frame=0;frame<110;frame++) {
    const [x,y,w,h] = crop || [0,0,1920,1080], side = Math.max(w,h);
    const points = Float32Array.from(Array.from({length:17},(_,joint)=>{
      const px = 950 + (joint%2?-90:90) + Math.sin(frame*.2+joint)*20;
      return [(height[joint]-y+(side-h)/2)/side,(px-x+(side-w)/2)/side, frame===50?.1:.95];
    }).flat());
    crop = trackPose(points,crop,1920,1080).crop;
    poses.push(points);
  }
  return poses;
}

async function executeWorker(source, points, options, diagnostics = {}) {
  let frame = 0;
  const messages=[],inputs=[],canvasCalls=[];
  const clone = value => JSON.parse(JSON.stringify(value));
  // Deterministic extractor fixture isolates instrumentation from WASM/browser
  // decoding. Each preprocessing operation and full model input are compared;
  // the actual JS GRU and tracker run normally with the pinned weights.
  class Tensor { constructor(value) { this.value=value; } dataSync(){return points[frame];} }
  const operation = name => (...args) => new Tensor({op:name,args:args.map(a=>a instanceof Tensor?a.value:a)});
  const tf = {Tensor, setBackend:async()=>{},ready:async()=>{},tidy:f=>f(),
    browser:{fromPixels:operation('fromPixels')}, image:{resizeBilinear:operation('resizeBilinear')},
    gather:operation('gather'),cast:operation('cast'),expandDims:operation('expandDims'),pad:operation('pad')};
  const self={postMessage:message=>messages.push(clone(message))};
  const context={self,tf,Float32Array,Array,Math,console,poseFeatures,trackPose,classifyWindow,
    setWasmPath:()=>{}, fetch:async()=>({ok:true,json:async()=>({weights})}),
    loadTFLiteModel:async()=>({predict:input=>{inputs.push(clone(input.value));return new Tensor();}}),
    OffscreenCanvas:class {getContext(){return {
      setTransform:(...args)=>canvasCalls.push(['transform',...args]),drawImage:()=>{},
      getImageData:(...args)=>{canvasCalls.push(['crop',...args]);return {crop:args,frame};}
    };}}};
  const executable=source.replace(/^import .+;\n/gm,'');
  vm.runInNewContext(executable,context);
  await self.onmessage({data:{type:'init',base:'http://localhost/',options,diagnostics}});
  let closed=0;
  for(frame=0;frame<points.length;frame++) await self.onmessage({data:{type:'frame',time:frame/30,bitmap:{width:1920,height:1080,close:()=>closed++}}});
  assert.equal(closed,points.length);
  assert.ok(!messages.some(m=>m.type==='error'));
  return {messages:messages.filter(m=>m.type==='prediction'),inputs,canvasCalls};
}

test('optional traces preserve preprocessing, tracking and score outputs', async () => {
  const poses=trackedPoses();
  for(const options of [{handedness:'right',mirrored:false},{handedness:'left',mirrored:true}]) {
    const baseline=await executeWorker(workerSource,poses,options);
    const captured=await executeWorker(workerSource,poses,options,{trace:true});
    assert.ok(baseline.messages.every(message => !('trace' in message)));
    assert.deepEqual(captured.inputs,baseline.inputs);
    assert.deepEqual(captured.canvasCalls,baseline.canvasCalls);
    assert.deepEqual(captured.messages.map(m=>m.prediction),baseline.messages.map(m=>m.prediction));
    const samples=baseline.messages.flatMap(m=>m.prediction?[m.prediction]:[]);
    assert.ok(samples.length>20,'fixture must contain complete tracked windows');
    assert.equal(captured.messages[50].trace.valid,false,'fixture includes tracking interruption');
    assert.equal(captured.messages[51].prediction,null,'history resets after tracking interruption');
    assert.equal(captured.messages[79].prediction,null,'requires 30 new usable frames');
    assert.ok(captured.messages[80].prediction);
    assert.deepEqual(decodeScores(samples,poses.length/30),decodeScores(captured.messages.flatMap(m=>m.prediction?[m.prediction]:[]),poses.length/30));
    captured.messages.forEach((m,i)=>{
      assert.deepEqual(m.trace.points,Array.from(poses[i]));
      assert.deepEqual(m.trace.features,Array.from(poseFeatures(poses[i],options.handedness==='left')));
      assert.equal(m.trace.time,i/30);
      assert.deepEqual(m.trace.prediction,m.prediction);
    });
  }
});
