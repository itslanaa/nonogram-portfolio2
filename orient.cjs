module.exports=function orient(w,h,clues,mode){
 let rows=clues.slice(0,h),cols=clues.slice(h);
 if(mode&1){[w,h]=[h,w];[rows,cols]=[cols,rows]}
 if(mode&2){rows=rows.map(c=>c.slice().reverse());cols=cols.slice().reverse()}
 if(mode&4){cols=cols.map(c=>c.slice().reverse());rows=rows.slice().reverse()}
 return {w,h,clues:rows.concat(cols),restore(g){
   const out=new Uint8Array(w*h);
   for(let y=0;y<h;y++)for(let x=0;x<w;x++){
     const i=mode&2?w-1-x:x,j=mode&4?h-1-y:y;out[mode&1?i*h+j:j*w+i]=g[y*w+x];
   }
   return out;
 }};
};
