import {filters} from './filters.mjs';
// Match the training notebook: 2048-point centered STFT, 512 hop, Slaney filters and normalized DCT-II.
const N=2048, M=128, tau=2*Math.PI, hann=Float64Array.from({length:N},(_,i)=>.5-.5*Math.cos(tau*i/N));
const cos=hann.map((_,i)=>Math.cos(tau*i/N)),sin=hann.map((_,i)=>Math.sin(tau*i/N));
const reorder=Uint16Array.from({length:N},(_,i)=>{let j=0;for(let k=0;k<11;k++,i>>=1)j=j*2+(i&1);return j});
const dct=Float64Array.from({length:40*M},(_,p)=>{
  const q=p>>7;return Math.sqrt((q===0?1:2)/M)*Math.cos(Math.PI*q*((p%M)+.5)/M);
});
function power(samples,start,re,im){
  im.fill(0);
  for(let i=0;i<N;i++)re[reorder[i]]=(samples[start+i]??0)*hann[i];
  for(let size=2;size<=N;size*=2){
    const half=size>>1,step=N/size;
    for(let i=0;i<N;i+=size)for(let j=0;j<half;j++){
      const k=i+j,l=k+half,c=cos[j*step],s=sin[j*step];
      const a=re[l]*c+im[l]*s,b=im[l]*c-re[l]*s;
      re[l]=re[k]-a;im[l]=im[k]-b;re[k]+=a;im[k]+=b;
    }
  }
  for(let i=0;i<=N/2;i++)re[i]=re[i]*re[i]+im[i]*im[i];
}
export function mfcc(samples){
  let energy=0; for(const x of samples)energy+=x*x;
  if(!samples.length||!Number.isFinite(energy)||energy/samples.length<1e-8)throw Error('The selected segment is silent. Try a clearer speech clip.');
  const frames=Math.min(130,Math.floor(samples.length/512)+1), db=new Float64Array(frames*M);
  let peak=-Infinity;
  const re=new Float64Array(N),im=new Float64Array(N);
  for(let t=0;t<frames;t++){
    power(samples,t*512-1024,re,im);
    for(let m=0;m<M;m++){
      let v=0;for(const [k,w] of filters[m])v+=w*re[k];
      db[t*M+m]=10*Math.log10(Math.max(v,1e-10));peak=Math.max(peak,db[t*M+m]);
    }
  }
  const out=new Float32Array(130*40);
  for(let t=0;t<frames;t++)for(let q=0;q<40;q++){
    let v=0;for(let j=0;j<M;j++)v+=dct[q*M+j]*Math.max(peak-80,db[t*M+j]);
    out[t*40+q]=v;
  }
  return out;
}
