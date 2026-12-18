const assert = require('node:assert/strict');
const test = require('node:test');
const Q = require('./sim-bun-native-v3-items');
const level = require('./assets/maps/levels.json').find(x=>x.qqt_id===806);
function game(seed){
  const s=new Q.Sim(seed);
  s.reset(level,{nativeItems:true,nativeTrap:true,teams:[0,1]});
  return require('./self_respawn_preview').attach(s);
}
test('carry returns both players to their own opening even under a bomb',()=>{
  const pairs=new Set();
  for(let seed=1;seed<=128;seed++){
    const s=game(seed);pairs.add(String(s.pos));
    for(let p=0;p<2;p++){
      const start=Array.from(s.pos.slice(2*p,2*p+2));
      assert(level.bun_spawns[p].some(([r,c])=>start[0]===r+.5&&start[1]===c+.5));
      s.fuse[Math.floor(start[0])*15+Math.floor(start[1])]=10;
      s._killPlayer(p);assert.deepEqual(s.bunSpawnPos[p],start);
      s.lastDied.fill(false);s.bunRespawn[p]=1;s.pos[2*p]=9.5;s._bunRespawnStep();
      assert(s.alive[p]);assert.deepEqual(Array.from(s.pos.slice(2*p,2*p+2)),start);
    }
  }
  assert.equal(pairs.size,16);
});
test('one key press places just the selected item even when inventory shifts',()=>{
  const src=require('node:fs').readFileSync(__dirname+'/app.js','utf8');
  const s=game(17),handlers={};
  const ctx={sim:s,QQT:Q,QQTControls:require('./controls'),window:{addEventListener:(k,f)=>handlers[k]=f},document:{querySelector:()=>null},held:new Set(),unlockAudio(){},localHumanControls:()=>true};
  require('node:vm').runInNewContext('let itemSlot=0,itemCell=-1,bombCell=-1;'+src.slice(src.indexOf('function humanCell()'),src.indexOf('async function loadPublishedModel'))+src.slice(src.indexOf("window.addEventListener('keydown'"),src.indexOf('function clearHeldControls()')),ctx);
  s.itemSlots[0]=[{item:1,count:2},{item:2,count:1},{item:3,count:1}];s._syncHeldItem(0);
  const key={code:'Digit2',target:{},preventDefault(){}};
  handlers.keydown(key);const a=ctx.humanAction();assert.equal(a[6],1);assert.equal(a[2],1);
  s.step([a,[4,0,0]]);assert.equal(s.fieldItem[a[5]],2);assert.deepEqual(s.itemSlots[0],[{item:1,count:2},{item:3,count:1}]);
  handlers.keydown({...key,repeat:true});assert.equal(ctx.humanAction()[2],0);
  handlers.keyup(key);handlers.keydown(key);assert.equal(ctx.humanAction()[2],1);
});
