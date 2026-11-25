/* Exercise the shipped UI state logic without writing to a user's store. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor() {
    this.value = '';
    this.textContent = '';
    this.hidden = false;
    this.children = [];
    this.dataset = {};
    this.listeners = {};
    this.readyState = 1;
    this.currentTime = 0;
    this.classList = {toggle: () => false};
  }
  replaceChildren(...nodes) { this.children = nodes; }
  append(...nodes) { this.children.push(...nodes); }
  add(node) { this.children.push(node); }
  setAttribute() {}
  querySelector() { return new Element(); }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  pause() { this.paused = true; }
  async play() { this.paused = false; this.listeners.play?.(); }
}

async function main() {
  const source = fs.readFileSync(process.argv[2], 'utf8').replace(/\bstart\(\);\s*$/, '');
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }
  element('mode').value = 'followup';
  element('speed').value = '1';
  let failRequest = null;
  let confirmationCount = 0;
  const savedRecords = new Map();
  const context = vm.createContext({
    console,
    document: {getElementById: element, createElement: () => new Element()},
    Option: function(text, value) { this.text = text; this.value = value; },
    window: {addEventListener() {}, confirm() { confirmationCount++; return false; }},
    location: {protocol: 'http:'},
    URL: {revokeObjectURL() {}},
    fetch: async (path, options) => {
      if (failRequest === 'network') throw new Error('Lỗi mạng giả lập');
      if (failRequest === 'conflict') return {ok:false, json:async () => ({error:'Xung đột phiên bản giả lập'})};
      if (path.startsWith('/api/map')) return {ok:true, json:async () => ({frames:[{source_seconds:0.02,player_pts:0}],duration:600,missing_ranges:[]})};
      if (path === '/api/hint') {
        const body = JSON.parse(options.body);
        const record = {id:'hint:'+body.scope_id,scope_id:body.scope_id,session_id:'S05',kind:'hint',status:'saved',
          note:body.note,revision:body.revision+1,machine_proposals:[],normalized_interpretation:{assertions:[]}};
        savedRecords.set(record.id, record);
        return {ok:true,json:async () => record};
      }
      if (path === '/api/observer-O') {
        const body = JSON.parse(options.body);
        const record = {id:'observer_O:'+body.scope_id,scope_id:body.scope_id,session_id:'S05',
          kind:'observer_O',status:'completed',value:body.value,unknown_reason:body.unknown_reason,
          revision:body.revision+1};
        savedRecords.set(record.id,record);
        return {ok:true,json:async () => record};
      }
      throw new Error('Unexpected mocked request '+path);
    }
  });
  vm.runInContext(source+'\nglobalThis.api = {state, select, play, saveHint, hasUnsavedChanges, loadDecision, formSignature};', context);
  const {api} = context;
  const first = {id:'after_plan01:Q001',session_id:'S05',priority:1,start:320,end:325};
  const second = {id:'after_plan01:Q002',session_id:'S05',priority:1,start:420,end:425};
  api.state.data = {regions:[first,second],candidates:[],ratings:[],sessions:[{id:'S05',player_file:'media/S05.mp4'}]};
  api.state.notes = {};
  api.state.scopeItems = new Set([first.id,second.id]);
  api.state.token = 'test';
  api.state.noteHints = true;
  const results = [];
  function check(name, condition) {
    assert.ok(condition, name);
    results.push({check:name,status:'pass'});
  }
  await api.select(first);
  check('selecting_a_new_scope_has_no_unsaved_changes', !api.hasUnsavedChanges());
  await api.play(0);
  check('playing_and_seeking_video_does_not_change_form_baseline', !api.hasUnsavedChanges());
  const note = '  Không gật, có nhắm mắt.  ';
  element('hintNote').value = note;
  check('editing_only_note_is_detected_as_unsaved', api.hasUnsavedChanges());
  await api.saveHint();
  check('successful_note_save_updates_baseline_and_preserves_spaces', !api.hasUnsavedChanges() && element('hintNote').value===note);
  await api.select(first);
  check('clicking_same_item_after_save_has_no_false_warning', !api.hasUnsavedChanges() && confirmationCount===0);
  await api.select(second);
  check('switching_item_after_save_has_no_false_warning', api.state.item.id===second.id && confirmationCount===0);
  await api.select(first);
  check('return_to_saved_item_restores_verbatim_note', element('hintNote').value===note && !api.hasUnsavedChanges());
  element('hintNote').value = 'Bản nhận xét còn chưa gửi được';
  failRequest = 'network';
  await api.saveHint();
  check('network_failure_retains_unsaved_text_and_does_not_claim_success', api.hasUnsavedChanges() && element('hintNote').value==='Bản nhận xét còn chưa gửi được' && element('hintMessage').textContent.includes('Chưa lưu được'));
  failRequest = 'conflict';
  await api.saveHint();
  check('revision_conflict_retains_user_draft', api.hasUnsavedChanges() && element('hintMessage').textContent.includes('Xung đột'));
  await api.select(second);
  check('real_unsaved_change_blocks_switch_if_user_declines', api.state.item.id===first.id && confirmationCount===1);
  failRequest = null;
  await api.saveHint();
  await api.select(second);
  check('retry_then_switch_works_and_clears_unsaved_state', api.state.item.id===second.id && !api.hasUnsavedChanges());
  api.loadDecision({kind:'coverage',status:'limited',note:'Chất lượng có giới hạn'});
  check('coverage_baseline_after_save_is_stable', !api.hasUnsavedChanges());
  api.loadDecision({kind:'coverage',status:'cancelled',note:'old'});
  check('cancelled_restored_scope_opens_as_pending', element('coverageStatus').value==='pending' && !api.hasUnsavedChanges());
  api.state.data.allow_observer_O = true;
  api.state.savedObserverForm = JSON.stringify(['','']);
  await api.select(first);
  check('new_O_form_starts_blank', element('observerValue').value==='' && !api.hasUnsavedChanges());
  element('observerValue').value = 'O2';
  check('explicit_O_choice_is_detected_as_unsaved', api.hasUnsavedChanges());
  await element('saveObserver').onclick();
  check('saving_O_choice_updates_its_own_baseline', !api.hasUnsavedChanges() && element('observerMessage').textContent.includes('O2'));
  await api.select(second);
  await api.select(first);
  check('O_choice_returns_after_switching_scopes', element('observerValue').value==='O2' && !api.hasUnsavedChanges());
  const report = {status:'pass',check_count:results.length,checks:results,
    method:'shipped_frontend_logic_in_Node_VM_with_DOM_and_network_fixtures',user_store_writes:0};
  if (process.argv[3]) fs.writeFileSync(process.argv[3], JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report,null,2));
}

main().catch(error => { console.error(error); process.exitCode=1; });
