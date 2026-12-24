import {loadWeights,classify,labels} from './model.mjs';
import {mfcc} from './mfcc.mjs';
"use strict";
const input=document.querySelector("#audio"),player=document.querySelector("#player"),wave=document.querySelector("#wave"),ctx=wave.getContext("2d"),rec=document.querySelector("#record"),stop=document.querySelector("#stop"),analyze=document.querySelector("#analyze"),status=document.querySelector("#rec-status"),result=document.querySelector("#result"),err=document.querySelector("#error");
let file=null,url=null,stream=null,ac=null,source=null,processor=null,chunks=[],timer=null,start=0,token=0;
function node(tag,text,cls){const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;}
function draw(samples){ctx.clearRect(0,0,wave.width,wave.height);ctx.strokeStyle="#dccbc0";ctx.beginPath();ctx.moveTo(0,wave.height/2);ctx.lineTo(wave.width,wave.height/2);ctx.stroke();if(!samples)return;ctx.strokeStyle="#a84c19";ctx.beginPath();for(let x=0;x<wave.width;x++){let a=Math.floor(x*samples.length/wave.width),b=Math.max(a+1,Math.floor((x+1)*samples.length/wave.width)),max=0;for(let i=a;i<Math.min(b,samples.length);i++)max=Math.max(max,Math.abs(samples[i]));ctx.moveTo(x,wave.height/2-max*wave.height/2);ctx.lineTo(x,wave.height/2+max*wave.height/2);}ctx.stroke();}
draw();
function showError(message){err.hidden=false;err.textContent=message;}

const empty=result.innerHTML, resultPanel=document.querySelector('.result-panel');
function resetResult(){
 result.className='empty-state';result.innerHTML=empty;err.hidden=true;err.textContent='';
}
function reveal(){
 if(matchMedia('(max-width:850px)').matches)resultPanel.scrollIntoView({block:'start'});
}
function fail(message){resetResult();err.hidden=false;err.textContent=message;reveal();}
function wav(samples,rate){const buffer=new ArrayBuffer(44+samples.length*2),v=new DataView(buffer);const str=(offset,s)=>[...s].forEach((c,i)=>v.setUint8(offset+i,c.charCodeAt(0)));str(0,"RIFF");v.setUint32(4,36+samples.length*2,true);str(8,"WAVE");str(12,"fmt ");v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,rate,true);v.setUint32(28,rate*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,"data");v.setUint32(40,samples.length*2,true);for(let i=0;i<samples.length;i++){let s=Math.max(-1,Math.min(1,samples[i]));v.setInt16(44+2*i,s<0?s*0x8000:s*0x7fff,true);}return new File([buffer],"microphone.wav",{type:"audio/wav"});}
function bar(score){const row=node("div",undefined,"bar-row"),track=node("div",undefined,"bar-track"),fill=node("div",undefined,"bar-fill");fill.style.width=(score.value*100)+"%";track.append(fill);row.append(node("span",score.label),track,node("strong",(score.value*100).toFixed(1)+"%"));return row;}
const get=id=>document.getElementById(id);
let inputs=null,busy=false;
function duration(seconds){get('duration').textContent='0:'+String(Math.floor(seconds)).padStart(2,'0')}
function clearAudio(){
  token++;inputs=null;resetResult();player.pause();player.removeAttribute('src');player.load();player.hidden=true;
  if(url)URL.revokeObjectURL(url);url=null;file=null;draw();duration(0);analyze.disabled=true;get('clear').disabled=true;
  status.textContent='Microphone off · 10 second limit';
}
function lock(on){rec.disabled=on;get('choose').disabled=on;input.disabled=on;get('clear').disabled=on||!file;analyze.disabled=on||!inputs}
async function setAudio(f){
  clearAudio();if(!f)return;const current=token;
  if(f.size>10*1024*1024)return fail('Choose a clip of 10 MB or less.');
  if(!/\.(wav|flac|ogg)$/i.test(f.name))return fail('Choose a WAV, FLAC or Ogg file.');
  file=f;get('clear').disabled=false;status.textContent='Reading clip…';
  try{
    const offline=new OfflineAudioContext(1,1,22050);
    const decoded=await offline.decodeAudioData(await f.arrayBuffer());
    if(token!==current)return;
    if(decoded.numberOfChannels>2||decoded.duration<1)throw Error('Use at least one second of mono or stereo speech.');
    const left=decoded.getChannelData(0),right=decoded.numberOfChannels===2?decoded.getChannelData(1):left;
    const seg=left.slice(11025,11025+66150);
    for(let i=0;i<seg.length;i++)seg[i]=(seg[i]+right[11025+i])/2;
    draw(left);duration(decoded.duration);
    url=URL.createObjectURL(f);player.src=url;player.hidden=false;
    inputs=seg;analyze.disabled=false;status.textContent=f.name+' · '+decoded.duration.toFixed(1)+' s';
  }catch(e){if(token===current){clearAudio();fail(e.name==='Error'?e.message:'This browser could not decode the file. Try a PCM WAV clip.')}}
}
input.onchange=()=>{const f=input.files[0];input.value='';if(f)setAudio(f)};
get('choose').onclick=()=>input.click();get('clear').onclick=clearAudio;
async function finish(save){
  if(busy)return;busy=true;
  clearInterval(timer);timer=null;stop.disabled=true;
  const rate=ac?.sampleRate;
  if(processor)processor.onaudioprocess=null;
  processor?.disconnect();source?.disconnect();stream?.getTracks().forEach(t=>t.stop());
  if(ac)await ac.close().catch(()=>{});ac=null;stream=null;source=null;processor=null;
  stop.hidden=true;rec.hidden=false;busy=false;lock(false);
  const length=chunks.reduce((s,c)=>s+c.length,0);
  if(save&&rate&&length){
    const samples=new Float32Array(length);let off=0;
    for(const c of chunks){samples.set(c,off);off+=c.length}
    chunks=[];await setAudio(wav(samples.subarray(0,rate*10),rate));
  }else{chunks=[];if(save)fail('Record at least one second of speech.')}
}
rec.onclick=async()=>{
  if(busy||stream)return;
  err.hidden=true;lock(true);player.pause();
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw Error('Microphone access is unavailable. Upload a recording instead.');
    stream=await navigator.mediaDevices.getUserMedia({audio:true});
    clearAudio();ac=new AudioContext();await ac.resume();
    source=ac.createMediaStreamSource(stream);processor=ac.createScriptProcessor(4096,1,1);chunks=[];
    processor.onaudioprocess=e=>{const a=new Float32Array(e.inputBuffer.getChannelData(0));chunks.push(a);draw(a)};
    source.connect(processor);processor.connect(ac.destination);
    start=Date.now();stop.hidden=false;stop.disabled=false;rec.hidden=true;
    status.textContent='Recording · stops at 10 seconds';
    timer=setInterval(()=>{const sec=Math.floor((Date.now()-start)/1000);duration(sec);if(sec>=10)finish(true)},180);
  }catch(e){await finish(false);showError('Could not start the microphone. Allow microphone access or upload a WAV clip.')}
};
stop.onclick=()=>finish(true);
analyze.onclick=async()=>{
  if(!inputs)return;
  const id=token;lock(true);err.hidden=true;result.className='empty-state';result.textContent='Analyzing your clip…';
  try{
    const weights=await loadWeights();if(id!==token)return;
    const values=classify(mfcc(inputs),weights);
    const scores=values.map((value,i)=>({value,label:labels[i]})).sort((a,b)=>b.value-a.value);
    const box=node('div',undefined,'result-box');
    box.append(node('p','Highest-scoring expression','result-heading'),node('p',scores[0].label,'big-result'),node('small','A match to an acted speech category.'));
    result.className='prediction';result.replaceChildren(box,node('h3','All model scores','subhead'),...scores.map(bar));reveal();
  }catch(e){fail(e.message||'Analysis failed.')}finally{lock(false)}
};
window.addEventListener('pagehide',()=>{clearAudio();if(stream||ac)finish(false)});
loadWeights().catch(()=>{});
