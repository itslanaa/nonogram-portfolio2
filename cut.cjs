// A prefix with the same filled count and last bit reaches the same clue
// automaton state. Choices between successive such boundaries are independent.
module.exports=function fuse(w,h,A,B,random,penalty=0){
 const K=w*h,owner=new Int16Array(2*K);let nodes=2;
 for(let side=0;side<2;side++){
   const n=side?h:w,lines=side?w:h,step=side?w:1;
   for(let l=0;l<lines;l++){
     let delta=0,id=0;
     for(let j=0,k=side?K+l:w*l;j<n;j++,k+=step){
       delta+=A[k]-B[k];
       if(A[k]!==B[k]){if(!id)id=nodes++;owner[k]=id;}
       else if(!delta)id=0;
     }
   }
 }
 const head=new Int32Array(nodes).fill(-1),to=[],next=[],cap=[];
 function edge(a,b,u,v){
   to.push(b,a);next.push(head[a],head[b]);cap.push(u,v);
   head[a]=to.length-2;head[b]=to.length-1;
 }
 function unary(i,choice,cost){if(choice)edge(i,1,cost,0);else edge(0,i,cost,0);}
 for(let k=0;k<K;k++){
   const i=owner[k],j=owner[K+k],d=A[k]^A[K+k];
   if(!i&&!j)continue;
   if(i&&j){
     if(!d)edge(i,j,1,1);
     else{
       // A repulsive edge is rare near agreement. Try either valid cut
       // orientation; the completed fusion is always checked cell by cell.
       const s=+(random()<.5);unary(i,s,1);unary(j,1-s,1);
     }
   }else unary(i||j,d,1);
 }
 // Tiny biases choose among equal-energy solutions, helping repeated fusions.
 for(let i=2;i<nodes;i++)unary(i,+(random()<.5),penalty?random()*penalty:random()/(2*nodes));
 const levels=new Int32Array(nodes),queue=levels.slice(),cursor=levels.slice();
 for(;;){
   levels.fill(-1);levels[0]=0;queue[0]=0;let length=1;
   for(let z=0;z<length;z++)for(let e=head[queue[z]];e>=0;e=next[e]){
     const j=to[e];if(cap[e]>1e-9&&levels[j]<0){levels[j]=levels[queue[z]]+1;queue[length++]=j;}
   }
   if(levels[1]===-1)break;
   cursor.set(head);
   function flow(i,f){
     if(i===1)return f;
     for(let e=cursor[i];e>=0;cursor[i]=e=next[e]){
       const j=to[e];if(cap[e]<=1e-9||levels[j]!==levels[i]+1)continue;
       const used=flow(j,Math.min(f,cap[e]));if(used>1e-9){cap[e]-=used;cap[e^1]+=used;return used;}
     }
     return 0;
   }
   while(flow(0,1e9)>1e-9){}
 }
 const grid=A.slice();let miss=0;
 for(let k=0;k<2*K;k++)if(owner[k]&&levels[owner[k]]<0)grid[k]=B[k];
 for(let k=0;k<K;k++)miss+=grid[k]^grid[K+k];
 return {grid,miss};
};
