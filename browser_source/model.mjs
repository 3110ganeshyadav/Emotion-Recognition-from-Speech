// Unmodified Keras kernels, in channels-last order. Skip dropout at inference.
const F=Float32Array;
let pending;
export async function loadWeights(){
  if(!pending)pending=fetch('./weights.bin').then(async r=>{
    if(!r.ok)throw Error('Please refresh to load the model.');
    const bytes=await r.arrayBuffer();
    return new F(bytes);
  }).catch(err=>{pending=null;throw err});
  return pending;
}
function reader(w){
  let p=0;
  return n=>{if(p+n>w.length)throw Error('Incomplete model. Refresh and try again.');return w.subarray(p,p+=n)};
}
function addProduct(z,input,offset,size,W,cols,base=0){
  for(let i=0;i<size;i++){
    const x=input[offset+i]; if(x===0)continue;
    const ix=base+i*cols;
    for(let j=0;j<cols;j++)z[j]+=x*W[ix+j];
  }
}
function dense(x,read,out,softmax=false){
  const W=read(x.length*out), y=read(out).slice();
  addProduct(y,x,0,x.length,W,out);
  if(!softmax)return y.map(v=>Math.max(0,v));
  let m=Math.max(...y),t=0;
  for(let j=0;j<out;j++)t+=(y[j]=Math.exp(y[j]-m));
  return Array.from(y,v=>v/t);
}
function block(x,channels,out,read){
  const w=read(3*channels*out),b=read(out);
  const gamma=read(out), beta=read(out), mean=read(out),variance=read(out);
  const scale=gamma.map((v,i)=>v/Math.sqrt(variance[i]+0.001));
  const steps=Math.floor((x.length/channels-2)/2);
  const y=new F(steps*out).fill(-Infinity),acc=new F(out);
  for(let i=0;i<2*steps;i++){
    acc.set(b);addProduct(acc,x,i*channels,3*channels,w,out);
    const start=(i>>1)*out;
    for(let j=0;j<out;j++){
      const v=scale[j]*(Math.max(acc[j],0)-mean[j])+beta[j];
      if(v>y[start+j])y[start+j]=v;
    }
  }
  return y;
}
function lstm(x,read){
  const W=read(128*512),U=read(128*512),bias=read(512);
  const h=new F(128),c=new F(128),z=new F(512),sig=t=>1/(1+Math.exp(-t));
  for(let i=0;i<x.length;i+=128){
    z.set(bias);addProduct(z,x,i,128,W,512);addProduct(z,h,0,128,U,512);
    for(let j=0;j<128;j++){
      c[j]=sig(z[j+128])*c[j]+sig(z[j])*Math.tanh(z[j+256]);
      h[j]=sig(z[j+384])*Math.tanh(c[j]);
    }
  }
  return h;
}
export function classify(features,w){
  if(features.length!==5200||w.length!==182344)throw Error('Unexpected speech model format.');
  const read=reader(w);
  let x=block(features,40,64,read);
  x=block(x,64,128,read);
  return dense(dense(lstm(x,read),read,128),read,8,true);
}
export const labels=['Angry','Calm','Disgust','Fearful','Happy','Neutral','Sad','Surprised'];
