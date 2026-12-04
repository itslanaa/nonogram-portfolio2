const fs = require('node:fs');
const fuse = require('./cut.cjs');
const refine = require('./refine.cjs');
const orient = require('./orient.cjs');
const input = process.env.MAKEFUN_INPUT_DIR || '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const moduleCode = new WebAssembly.Module(fs.readFileSync(__dirname + '/project.wasm'));
const budget = 31000;
const checkpoints = [400, 900, 1700, 2600, 3900, 6000];
const base = {g:.3, limit:1700, rate:1};
const searches = [
  {g:.37, width:8, local:.06, global:.02, quant:256, limit:3900, rate:.85},
  {g:.32, width:20, local:.035, global:.04, random:true, limit:5600, rate:1.3},
  {g:.3, width:8, local:.05, limit:2500, rate:1.3},
  {g:.38, diffusion:[.93,.05,-.08], limit:6000, rate:1.65},
  {g:.34, width:4, local:.06, global:.01, adapt:true, limit:3600, rate:1.4},
  {g:.4, diffusion:[.9,.1,-.04], quant:64, limit:6000, rate:1.3},
];
const puzzles = fs.readdirSync(input).sort().map(id => {
  const text = fs.readFileSync(`${input}/${id}/puzzle.txt`, 'utf8');
  const [[w,h], ...clues] = text.trim().split('\n').map(line=>line.trim().split(/\s+/).map(Number));
  const cells = w*h;
  let operations = 3*cells;
  clues.forEach((runs,l)=>{
    const slack = (l<h?w:h)+2-runs.reduce((s,m)=>s+m+1,0);
    operations += runs.length*slack;
  });
  let seed=1;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296;
  return {id,w,h,clues,cost:operations/52000,miss:Infinity,arms:[],pool:new Map(),near:new Map(),random};
});

function makeArm(p, config) {
  const s = new WebAssembly.Instance(moduleCode).exports;
  const data = new Int32Array(s.memory.buffer, s.clue_buffer(), 140*76);
  p.clues.forEach((runs,l)=>data.set(runs, 76*l));
  s.configure(p.w, p.h);
  s.restart(config.random ? 2 : 0, 1);
  s.precision(config.quant || 0);
  s.adapt(.006, config.adapt ? 1 : 0);
  if(config.diffusion) s.diffusion(...config.diffusion);
  return {s, elapsed:0, miss:Infinity, previous:600, checkpoint:0};
}
let work = 0;
function advance(p, config, arm, steps) {
  const {s} = arm;
  const miss = s.search(config.g, steps, config.width||0, config.local||0, config.global||0);
  const count = s.used_iterations();
  arm.elapsed += count;
  work += count * p.cost * config.rate;
  if(Number.isFinite(arm.miss)) arm.previous = arm.miss;
  arm.miss = miss;
  if(arm.previous===miss && miss>p.miss && p.pool.has(config)) return;
  let candidate={miss,grid:new Uint8Array(s.memory.buffer,s.grid_buffer(),2*p.w*p.h).slice()};
  function keep(r){
    if(r.miss<p.miss){p.miss=r.miss;p.grid=r.grid;}
  }
  keep(candidate);
  if(!miss)return;
  if(miss<=10)p.near.set(config,candidate);
  if(miss<220 && config!==base){
    const donors=[p.grid,...p.pool.values()];
    for(const donor of donors){
      if(donor===candidate.grid)continue;
      const r=fuse(p.w,p.h,candidate.grid,donor,p.random);
      if(r.miss<=candidate.miss)candidate=r;
      keep(r);
      if(!p.miss)return;
    }
  }
  p.pool.set(config,candidate.grid);
}
for(const p of puzzles) {
  p.base=makeArm(p,base);
  advance(p,base,p.base,base.limit);
}

// Checkpoints keep each search resumable. Prefer a search that is approaching
// row/column agreement; charge a stalled search more than an untried one.
while(work < budget) {
  let selected, lowest = Infinity;
  for(const p of puzzles) if(p.miss) {
    for(const [i,config] of searches.entries()) {
      const arm = p.arms[i];
      if(arm && arm.elapsed >= config.limit) continue;
      let priority = .5*(i+1);
      if(arm) {
        priority += .02*(arm.miss-90) - .0008*arm.elapsed;
        if(arm.miss >= arm.previous) priority += 4;
        if(arm.elapsed < 1000) priority -= 10;
      }
      if(priority < lowest) {
        lowest = priority;
        selected = {p,i,config};
      }
    }
  }
  if(!selected) break;
  const {p,i,config} = selected;
  const arm = p.arms[i] ??= makeArm(p,config);
  const stop = Math.min(config.limit, checkpoints[arm.checkpoint++]);
  const remaining = Math.floor((budget-work)/(config.rate*p.cost));
  const n = Math.min(stop-arm.elapsed, remaining);
  if(n<=0) break;
  advance(p,config,arm,n);
  if(n===remaining && arm.s.used_iterations()===n) break;
}
const reserve=5700;
let rescue=0;
const remaining=puzzles.filter(p=>p.miss);
if(remaining.length>1){
  for(const p of remaining.filter(p=>p.base.miss>8)){
    const n=Math.min(2300,Math.floor((reserve-rescue)/(1.5*p.cost)));
    if(n<=0)break;
    advance(p,base,p.base,n);
    rescue+=p.base.s.used_iterations()*p.cost;
  }
}
function repair(p,source,steps,limit) {
  const scratch=makeArm(p,base).s;
  const rounds=Math.min(limit,Math.floor((reserve-rescue)/((steps+80)*p.cost)));
  if(rounds<=0)return;
  const r=refine(scratch,p.w,p.h,source,{steps,rounds});
  rescue+=(r.work+16*rounds)*p.cost;
  if(r.miss<p.miss){p.miss=r.miss;p.grid=r.grid;}
}
function merge(p,grid,miss) {
  const prior=p.grid;
  if(miss<p.miss){p.miss=miss;p.grid=grid;}
  if(!p.miss)return;
  const combined=fuse(p.w,p.h,prior,grid,p.random);
  if(combined.miss<p.miss){p.miss=combined.miss;p.grid=combined.grid;}
}
for(const p of remaining.filter(p=>p.miss).sort((a,b)=>a.miss-b.miss)){
  if(p.miss<=4){
    const raw=[...p.near.values()].sort((a,b)=>a.miss-b.miss)[0];
    repair(p,raw?.grid??p.grid,400,3);
  }
  if(!p.miss)continue;
  const o=orient(p.w,p.h,p.clues,5),K=p.w*p.h;
  const rotated={...o,cost:p.cost};
  const config=p.miss<=8?{g:.385,quant:1024,random:true}:{g:.37,quant:256};
  const s=makeArm(rotated,config).s;
  const n=Math.min(2400,Math.floor((reserve-rescue)/(.85*p.cost)));
  if(n<=0)continue;
  const m=s.search(config.g,n,8,.06,.02);
  rescue+=s.used_iterations()*.85*p.cost;
  const pair=new Uint8Array(s.memory.buffer,s.grid_buffer(),2*K);
  let donor=new Uint8Array(2*K);
  donor.set(o.restore(pair.subarray(K)));donor.set(o.restore(pair.subarray(0,K)),K);
  merge(p,donor,m);
  if(!p.miss)continue;
  const scratch=makeArm(p,base).s;
  const extra=Math.min(5500,Math.floor((reserve-rescue)/(.8*p.cost)));
  if(extra<=0)continue;
  const im=scratch.integer_search(91,extra,128,20,5,5,0,1);
  rescue+=scratch.used_iterations()*.8*p.cost;
  donor=new Uint8Array(scratch.memory.buffer,scratch.grid_buffer(),2*K).slice();
  merge(p,donor,im);
  if(p.miss&&p.miss<=24)repair(p,p.grid,400,4);
}
for(const {id,w,h,grid} of puzzles) {
  const lines = [];
  for(let y=0;y<h;y++) lines.push(Array.from(grid.subarray(y*w,(y+1)*w),v=>'.#'[v]).join(''));
  fs.mkdirSync(`${output}/${id}`, {recursive:true});
  fs.writeFileSync(`${output}/${id}/solution.txt`, lines.join('\n')+'\n');
}
