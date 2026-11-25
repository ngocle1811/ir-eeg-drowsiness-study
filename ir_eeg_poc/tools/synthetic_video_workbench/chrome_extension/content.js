(()=>{if(globalThis.__irFlowConnection)return;globalThis.__irFlowConnection=true;
const beat=()=>chrome.runtime.sendMessage({type:'heartbeat',snapshot:globalThis.IRFlowDOM.inspect()}).catch(()=>{});
const timer=setInterval(beat,3000);beat();
chrome.runtime.onMessage.addListener((msg,sender,reply)=>{if(msg.type==='detach'){clearInterval(timer);globalThis.__irFlowConnection=false;reply({detached:true});return;}if(msg.type==='command'){globalThis.IRFlowDOM.execute(msg.command).then(reply).catch(e=>reply({error:e.message}));return true;}});
})();
