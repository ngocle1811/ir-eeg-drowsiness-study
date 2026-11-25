/* Check saved-form state against deterministic local fixtures. */
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

class Element {
    constructor(tag, text = '') {
        this.tag = tag;
        this.textContent = text;
        this.value = '';
        this.children = [];
        this.dataset = {};
        this.listeners = {};
        this.disabled = false;
    }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    addEventListener(name, handler) { this.listeners[name] = handler; }
}

async function main() {
    const page = fs.readFileSync(process.argv[2], 'utf8');
    const script = page.match(/<script>([\s\S]*?)<\/script>/)[1];
    const created = [];
    const root = new Element('div');
    const loadError = new Element('p');
    const progress = new Element('p');
    const windowListeners = {};
    const current = new Map();
    let failure = null;
    let releaseSave = null;
    let delaySave = false;
    const context = {
        Map, JSON, String, Error, encodeURIComponent,
        window: {addEventListener: (name, handler) => { windowListeners[name] = handler; }},
        document: {
            createElement(tag) {
                const node = new Element(tag);
                created.push(node);
                return node;
            },
            getElementById: id => ({cases: root, reviewProgress: progress, loadError})[id],
            querySelector: () => created.find(node => node.dataset.dirty === 'true') || null
        },
        async fetch(url, options = {}) {
            if (url === '/api/data') {
                return {ok: true, json: async () => ({token: 'fixture', records: [], data: {cases: [
                    {id: 'C01', title: 'Fixture', reason: 'Crop', original_note: 'original', images: ['test.jpg']}
                ]}})};
            }
            assert.equal(url, '/api/save');
            if (delaySave) await new Promise(resolve => { releaseSave = resolve; });
            if (failure === 'network') throw new Error('network fixture');
            if (failure === 'conflict') return {ok: false, json: async () => ({error: 'revision fixture'})};
            const body = JSON.parse(options.body);
            const record = {...body, id: body.case_id, revision: body.revision + 1};
            current.set(record.id, record);
            return {ok: true, json: async () => ({record, message: 'saved fixture'})};
        }
    };
    await vm.runInNewContext(script, context);
    const select = created.find(node => node.tag === 'select');
    const note = created.find(node => node.tag === 'textarea');
    const button = created.find(node => node.tag === 'button');
    const box = created.find(node => node.dataset.dirty !== undefined);
    const status = created.find(node => node.className === 'status');
    const results = [];
    function check(name, condition) {
        assert.ok(condition, name);
        results.push({check: name, status: 'pass'});
    }
    check('initial_choice_blank_and_clean', select.value === '' && box.dataset.dirty === 'false');
    check('initial_progress_counts_saved_cases', progress.textContent.includes('0/1'));
    select.value = 'usable';
    note.value = 'giữ câu gốc  ';
    select.listeners.change();
    note.listeners.input();
    check('editing_marks_form_dirty', box.dataset.dirty === 'true');
    await button.onclick();
    check('save_preserves_spaces_and_clears_dirty', current.get('C01').note === 'giữ câu gốc  ' && box.dataset.dirty === 'false');
    check('saved_progress_reports_completed_case', progress.textContent.includes('1/1'));
    let prevented = false;
    windowListeners.beforeunload({preventDefault() { prevented = true; }});
    check('saved_form_has_no_false_unsaved_warning', prevented === false);
    note.value = 'new draft';
    note.listeners.input();
    failure = 'network';
    await button.onclick();
    check('network_failure_retains_dirty_draft', note.value === 'new draft' && box.dataset.dirty === 'true' && !button.disabled);
    failure = 'conflict';
    await button.onclick();
    check('conflict_retains_draft_and_old_revision', note.value === 'new draft' && box.dataset.dirty === 'true' && current.get('C01').revision === 1);
    failure = null;
    await button.onclick();
    check('retry_saves_correct_revision', current.get('C01').revision === 2 && box.dataset.dirty === 'false');
    delaySave = true;
    note.value = 'submitted note';
    note.listeners.input();
    const saving = button.onclick();
    await Promise.resolve();
    check('save_button_disabled_during_request', button.disabled);
    note.value = 'typed while saving';
    note.listeners.input();
    releaseSave();
    await saving;
    check('new_input_during_save_remains_unsaved', current.get('C01').note === 'submitted note' && note.value === 'typed while saving' && box.dataset.dirty === 'true');
    prevented = false;
    windowListeners.beforeunload({preventDefault() { prevented = true; }});
    check('actual_unsaved_change_warns_on_exit', prevented);
    const report = {status: 'pass', check_count: results.length, checks: results,
        method: 'shipped_HTML_JavaScript_in_Node_VM_with_DOM_and_network_fixtures', live_store_writes: 0};
    fs.writeFileSync(process.argv[3], JSON.stringify(report, null, 2));
    console.log(JSON.stringify({status: 'pass', check_count: results.length}));
}

main().catch(error => { console.error(error); process.exitCode = 1; });
