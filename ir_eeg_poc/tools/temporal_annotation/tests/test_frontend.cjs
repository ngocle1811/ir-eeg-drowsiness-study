// Pure JavaScript tests with a minimal fake DOM. NOT a real-browser/UI check.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const elements=new Map(),listeners={},radios=['O0','O1','O2','unknown'].map(value=>({value,checked:false,addEventListener(){}}));
function el(id){if(!elements.has(id))elements.set(id,{id,tagName:'DIV',value:'',checked:false,hidden:false,disabled:false,dataset:{},style:{},children:[],textContent:'',className:'',addEventListener(){},replaceChildren(){this.children=[];},append(...x){this.children.push(...x);},setAttribute(){},pause(){this.paused=true;},querySelectorAll(){return []},options:[],closest(){return null;}});return elements.get(id);}
const document={getElementById:el,querySelectorAll:s=>s.includes('name=rating')?radios:[],querySelector:s=>s==='input[name=rating]:checked'?radios.find(x=>x.checked):s==='dialog[open]'?null:null,addEventListener:(n,f)=>listeners[n]=f,createElement:t=>({...el('created-'+Math.random()),tagName:t.toUpperCase()})};
const context={document,window:{addEventListener(){}},console,URL:{createObjectURL(){return 'blob:test'},revokeObjectURL(){}},Blob,fetch:async()=>{throw new Error('SYNTHETIC transport failure')},setTimeout:()=>1,clearTimeout(){},Date,Promise,Number,Object,JSON};vm.createContext(context);
let code=fs.readFileSync(path.join(__dirname,'../web/app.js'),'utf8');code=code.replace('safe(init);','');vm.runInContext(code,context);
async function run(code){return vm.runInContext(code,context);}
(async()=>{
    await run("state.boot={token:'synthetic',reviewer:{reviewer_id:'A'},manifest:{sessions:[],observer_tasks:[]},forms:{},observation_locked:false};state.session={id:'S01',duration:10};state.window={id:'S01:w000',target_start:0,target_end:5,context_start:0,context_end:0,partial_tail:false};state.windows=[state.window];");
    // Failure never presents a saved state and retains typed Vietnamese text.
    radios[1].checked=true;el('notes').value='GIẢ ĐỊNH: thử giữ ghi chú có dấu';el('reason').value='';
    await run('state.dirty=true;');
    await assert.rejects(run('saveRating(false)'),/SYNTHETIC transport failure/);
    assert.equal(await run('state.dirty'),true);assert.equal(el('notes').value,'GIẢ ĐỊNH: thử giữ ghi chú có dấu');
    await run("showError(new Error('SYNTHETIC disk full'))");assert.match(el('saveState').textContent,/Chưa xác nhận lưu/);assert.equal(el('errorBanner').hidden,false);
    // Shortcuts must be suppressed in note/number/select inputs.
    for(const tagName of ['INPUT','TEXTAREA','SELECT']){let prevented=false;listeners.keydown({key:'2',target:{tagName},preventDefault(){prevented=true;}});assert.equal(prevented,false);}
    // A boundary is rejected unless the source frame is confirmed.
    assert.throws(()=>vm.runInContext("state.confirmed=null;setBoundary('onset')",context),/khung gốc/);
    await run("state.pass='events';state.confirmed={decoded_id:3,source_seconds:4.8};setBoundary('onset');");assert.equal(el('onset').value,'4.800');assert.equal(el('onset').dataset.frame,3);
    // Partial form persists independently of complete event records.
    await run("api=async()=>({form:{session_id:'S01',revision:1,data:eventFormData()}});state.eventFormRevision=0;flushEventForm();");
    assert.equal(await run('state.eventDirty'),false);assert.equal(await run('state.boot.forms.S01.data.fields.onset.value'),'4.800');
    // Pending autosave failure does not permanently prevent a retry.
    await run("state.pass='observation';state.dirty=true;state.pending=Promise.reject(new Error('previous'));saveRating=async()=>{state.dirty=false;};flush();");assert.equal(await run('state.dirty'),false);
    console.log('PASS: 6 frontend logic groups (fake DOM only; no visual/browser claims)');
})().catch(e=>{console.error(e);process.exitCode=1;});
