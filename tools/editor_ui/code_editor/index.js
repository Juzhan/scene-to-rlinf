import {basicSetup} from 'codemirror';
import {EditorState} from '@codemirror/state';
import {EditorView, keymap} from '@codemirror/view';
import {indentWithTab} from '@codemirror/commands';
import {python} from '@codemirror/lang-python';
import {yaml} from '@codemirror/lang-yaml';
import {json} from '@codemirror/lang-json';
import {autocompletion} from '@codemirror/autocomplete';
import {setDiagnostics} from '@codemirror/lint';

// Suggest only fields in the annotated observation type. No language server or code execution.
export function observationCompletion(classes) {
  return context => {
    const match = context.matchBefore(/obs(?:\.[\w]*)+/);
    if (!match) return null;
    const prefix = context.state.sliceDoc(0, match.from);
    const annotations = [...prefix.matchAll(/\bobs\s*:\s*['"]?(\w+)/g)];
    const root = annotations.at(-1)?.[1];
    let fields = classes[root || 'Obs'];
    if (!fields) return null;
    const parts = match.text.split('.').slice(1), partial = parts.pop();
    for (const part of parts) fields = classes[fields?.[part]?.type];
    if (!fields) return null;
    return {from: context.pos - partial.length, options: Object.entries(fields).map(([label, item]) =>
      ({label, type: 'property', detail: item.type, info: item.detail})), validFor: /^\w*$/};
  };
}

export function createEditor(parent, {text, path, readonly, classes, onChange, onSave}) {
  const language = path.endsWith('.py') ? python() : /\.ya?ml$/.test(path) ? yaml() : path.endsWith('.json') ? json() : [];
  const view = new EditorView({parent, state: EditorState.create({doc: text, extensions: [basicSetup, language,
    keymap.of([{key: 'Mod-s', run: () => { onSave(); return true; }}, indentWithTab]),
    EditorState.readOnly.of(readonly), EditorView.editable.of(!readonly),
    autocompletion({override: [observationCompletion(classes)]}),
    EditorView.updateListener.of(update => { if (update.docChanged) onChange(update.state.doc.toString()); }),
    EditorView.theme({'&': {height: '100%', fontSize: '13px'}, '.cm-scroller': {overflow: 'auto', fontFamily: 'monospace'},
      '.cm-content': {padding: '14px 0'}, '.cm-gutters': {backgroundColor: '#f4f6f8', borderRight: '1px solid #e5e9ef'},
      '&.cm-focused': {outline: 'none'}})
  ]})});
  return {
    destroy: () => view.destroy(),
    jump(line) { const position = view.state.doc.line(Math.max(1, Math.min(line, view.state.doc.lines))); view.dispatch({selection: {anchor: position.from}, effects: EditorView.scrollIntoView(position.from, {y: 'center'})}); view.focus(); },
    diagnostics(items) { view.dispatch(setDiagnostics(view.state, items.map(item => { const line = view.state.doc.line(Math.max(1, Math.min(item.line, view.state.doc.lines))); return {from: Math.min(line.to, line.from + Math.max(0, item.column - 1)), to: line.to, severity: 'error', message: item.message}; }))); }
  };
}
