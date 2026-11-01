const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');
const source = fs.readFileSync('apps/assistant/static/app.js','utf8').split('(async()=>{try{state.meta=')[0];
function setup(){
  const calls=[], saved=new Map();
  const context=vm.createContext({crypto:webcrypto,AbortController,console,
    document:{addEventListener(){},querySelector(){return {}; }},
    sessionStorage:{setItem:(k,v)=>saved.set(k,v)},
    fetch:(url,options)=>new Promise((resolve,reject)=>calls.push({url,options,resolve,reject}))});
  vm.runInContext(source+'\nrender=()=>{}; globalThis.ui={state,submitIntake,chooseService,reset};',context);
  context.ui.state.user={id:'customer-test'};
  return {ui:context.ui,calls,saved};
}
const response=flow=>({ok:true,json:async()=>({id:flow,text:flow,routing:{flow,kind:'SUPPORTED'}})});
const tick=()=>new Promise(resolve=>setImmediate(resolve));
for(const oldFails of [false,true]){
  test(`late ${oldFails?'error':'success'} cannot replace a newer service or release its busy flag`,async()=>{
    const {ui,calls}=setup();
    const first=ui.submitIntake('old request');
    const second=ui.chooseService('reminder');
    assert.equal(calls[0].options.signal.aborted,true);
    assert.equal(JSON.parse(calls[1].options.body).selected_flow,'reminder');
    // Deliberately ignore AbortSignal: identity guards must work even if cancellation loses the race.
    if(oldFails)calls[0].reject(new Error('late error'));else calls[0].resolve(response('calculator'));
    await first;
    assert.equal(ui.state.busy,true);
    assert.equal(ui.state.error,'');
    assert.equal(ui.state.pending.request,undefined);
    calls[1].resolve(response('reminder'));await second;
    assert.equal(ui.state.draft.kind,'reminder');
    assert.equal(ui.state.draft.source,'USER_SELECTION');
    assert.equal(ui.state.busy,false);
  });
}
test('late response after reset leaves no orphan draft or exception',async()=>{
  const {ui,calls,saved}=setup();const first=ui.submitIntake('old request');
  ui.reset();calls[0].resolve(response('calculator'));await first;
  assert.equal(ui.state.pending,null);assert.equal(ui.state.draft,null);
  assert.equal(ui.state.busy,false);assert.equal(ui.state.error,'');
  assert.equal(JSON.parse(saved.get('luma-pending-customer-test')).pending,null);
});
test('failed intake retains content and idempotency key for retry',async()=>{
  const {ui,calls}=setup();const first=ui.chooseService('calculator');
  const key=calls[0].options.headers['Idempotency-Key'];calls[0].reject(new Error('offline'));await first;
  assert.ok(ui.state.error);assert.ok(ui.state.text);assert.equal(ui.state.busy,false);
  const retry=ui.submitIntake(ui.state.text);assert.equal(calls[1].options.headers['Idempotency-Key'],key);
  calls[1].resolve(response('calculator'));await retry;assert.equal(ui.state.draft.kind,'calculator');
});
test('rapid choices preserve only last selection and use distinct keys',async()=>{
  const {ui,calls}=setup();const first=ui.chooseService('calculator');const second=ui.chooseService('reminder');
  calls[1].resolve(response('reminder'));await second;calls[0].resolve(response('calculator'));await first;await tick();
  assert.equal(ui.state.draft.kind,'reminder');assert.equal(ui.state.pending.request.id,'reminder');
  assert.notEqual(calls[0].options.headers['Idempotency-Key'],calls[1].options.headers['Idempotency-Key']);
});
