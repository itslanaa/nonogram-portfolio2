const fuse=require('./cut.cjs');
module.exports=function refine(s,w,h,source,opt={}){
 const K=w*h,buf=new Uint8Array(s.memory.buffer,s.grid_buffer(),2*K);
 let seed=opt.seed??122;
 const rand=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296;
 const miss=g=>g.subarray(0,K).reduce((v,b,k)=>v+(b^g[k+K]),0);
 let best={grid:source,miss:miss(source)},pool=[best],work=0;
 for(let t=0;t<(opt.rounds??100)&&best.miss;t++){
   const parent=t%3===0?pool[rand()*pool.length|0]:best;
   buf.set(parent.grid);
   const bad=[];for(let k=0;k<K;k++)if(buf[k]!==buf[K+k])bad.push(k);
   let center=bad[rand()*bad.length|0];
   if(rand()<.22)center=rand()*K|0;
   const rx=4+rand()*w*.52|0,ry=4+rand()*h*.52|0;
   s.seed_region(center%w,center/w|0,rx,ry,1.4+rand()*1.8,.6+rand()*2,seed);
   s.precision(t%3?256:0);
   const steps=(opt.steps??200)+(t%4)*20;
   const found=s.search(.32+rand()*.075,steps,8,.04+rand()*.06,.015);
   work+=s.used_iterations();
   let child={grid:buf.slice(),miss:found};
   if(!child.miss){best=child;break;}
   if(child.miss<best.miss)best=child;
   for(let j=0;j<8;j++){
     const other=j===0?parent:j%2?best:pool[rand()*pool.length|0];
     const result=fuse(w,h,child.grid,other.grid,rand,j%4===0?.25:0);
     if(result.miss<=child.miss)child=result;
     if(result.miss<=best.miss)best=result;
   }
   if(pool.length<10)pool.push(child);
   else pool[t%pool.length]=child;
 }
 return {...best,work};
};
