import {createEditor} from './vendor/code-editor.js';
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

export function createWorkspace({api, toast, kick, root}) {
  const panel = document.createElement('section');
  panel.id = 'rl-code'; panel.hidden = true;
  panel.innerHTML = `<header><div><b>项目代码</b><span class="code-project"></span></div>
    <button data-do="new">新建文件</button><button data-do="upload">上传代码 / ZIP</button>
    <button data-do="history">版本</button><button data-do="recoveries">恢复草稿</button><span class="grow"></span>
    <button data-do="diagnostics">语法检查</button><button data-do="check">项目检查</button><button data-do="smoke">短试运行</button>
    <button data-do="save" class="primary">保存项目</button><button data-do="close" aria-label="关闭代码面板">×</button></header>
    <div class="code-body"><nav class="code-files"></nav><main><div class="code-filebar"><b></b><span></span>
      <button data-do="download">下载当前文件</button><button data-do="reload">重新读取</button></div>
      <div class="code-editor"></div><div class="code-status" role="status"></div>
      <div class="code-output"><div class="code-diagnostics"></div><pre class="code-log"></pre></div></main>
      <aside class="code-versions" hidden></aside></div><input type="file" multiple hidden accept=".py,.yaml,.yml,.json,.toml,.md,.txt,.zip">`;
  root.append(panel);
  const find = q => panel.querySelector(q);
  let workspace, project, active, editor, classes = {}, buffers = new Map(), files = [], diagnostics = [], timer, checkTimer;
  let posting = Promise.resolve();
  const request = (action, body = {}) => api('code/' + action, {workspace, ...body});
  const status = (text, error = false) => { find('.code-status').textContent = text; find('.code-status').classList.toggle('error', error); };
  const dirty = () => [...buffers.values()].some(row => row.text !== row.base);
  const report = error => { status(error.message, true); toast(error.message, true); };
  function list() {
    find('.code-files').innerHTML = files.map(row => `<button data-file="${escapeHTML(row.path)}" class="${row.path === active ? 'selected' : ''}" title="${escapeHTML(row.path)}">${escapeHTML(row.path)}<span>${row.readonly ? '只读' : row.dirty || buffers.get(row.path)?.text !== buffers.get(row.path)?.base ? '•' : ''}</span></button>`).join('');
  }
  function paintDiagnostics(items) {
    diagnostics = items;
    find('.code-diagnostics').innerHTML = items.map((row, i) => `<button data-error="${i}">${escapeHTML(row.path)}:${row.line} — ${escapeHTML(row.message)}</button>`).join('');
    editor?.diagnostics(items.filter(row => row.path === active));
  }
  async function flush() {
    clearTimeout(timer);
    posting = posting.catch(() => {}).then(async () => {
      for (const [path, row] of buffers) {
        if (row.text === row.base) continue;
        const text = row.text;
        const result = await request('write', {path, text, revision: row.revision});
        row.base = text; row.revision = result.revision; row.dirty = result.dirty;
        const listed = files.find(item => item.path === path); if (listed) listed.dirty = result.dirty;
      }
      list(); kick();
    });
    return posting;
  }
  async function refresh(force = false) {
    const state = await api('code/state');
    if (workspace && workspace !== state.workspace) throw new Error('项目已切换，请关闭后重新打开代码面板');
    workspace = state.workspace; files = state.files; list();
    if (force && active) { classes = (await api('code/types')).classes; buffers.delete(active); await select(active); }
    return state;
  }
  async function select(path, line) {
    await flush();
    let row = buffers.get(path);
    if (!row) { row = await api('code/file?path=' + encodeURIComponent(path)); row.base = row.text; buffers.set(path, row); }
    active = path; editor?.destroy(); find('.code-editor').replaceChildren();
    find('.code-filebar b').textContent = path;
    find('.code-filebar span').textContent = row.readonly ? (path === 'observation.py' ? '由场景生成 · 用于 obs. 补全' : path === 'scene.yaml' ? '只读 · 从场景面板修改' : '只读 · 项目注册入口由系统维护') : '输入先存草稿，保存项目后生效';
    editor = createEditor(find('.code-editor'), {text: row.text, path, readonly: row.readonly, classes,
      onChange(text) { row.text = text; if (diagnostics.length) paintDiagnostics([]); list(); status('草稿有修改'); clearTimeout(timer); timer = setTimeout(() => flush().then(() => status('草稿已暂存 · 尚未保存项目')).catch(report), 800); },
      onSave: () => save().catch(report)});
    editor.diagnostics(diagnostics.filter(item => item.path === active));
    list(); if (line) editor.jump(line);
  }
  // The line of `class symbol` / `def symbol` in path (its draft if open), or nothing.
  async function lineOf(path, symbol) {
    if (!symbol) return undefined;
    let row = buffers.get(path);
    if (!row) { row = await api('code/file?path=' + encodeURIComponent(path)); row.base = row.text; buffers.set(path, row); }
    const name = symbol.replace(/[^\w]/g, '');
    const index = row.text.split('\n').findIndex(line => new RegExp(`^\\s*(async\\s+)?(class|def)\\s+${name}\\b`).test(line));
    if (index < 0) { status(`${path} 里没有找到 ${symbol}`, true); return undefined; }
    return index + 1;
  }
  async function save() {
    await flush();
    const result = await request('save');
    await refresh(true);
    paintDiagnostics([]);
    status('项目已保存 · 版本 ' + result.commit.slice(0, 8)); kick();
  }
  async function close() { await flush(); panel.hidden = true; buffers.clear(); clearTimeout(checkTimer); }
  async function showCheck() {
    clearTimeout(checkTimer);
    if (panel.hidden) return;
    const result = await api('code/check');
    if (result) {
      const names = {running: '运行中', passed: '通过', failed: '失败', timeout: '超时', cancelled: '已停止'};
      status(`${result.operation} · ${names[result.status]}${result.error ? ' · ' + result.error : ''}${result.stale ? ' · 对应旧草稿，修改后请重新检查' : ''}`, ['failed', 'timeout'].includes(result.status));
      find('.code-log').textContent = result.log;
      if (result.diagnostics?.length) paintDiagnostics(result.diagnostics);
      let stop = find('[data-do="stop"]');
      if (result.status === 'running' && !stop) { stop = document.createElement('button'); stop.dataset.do = 'stop'; stop.textContent = '停止检查'; find('.code-status').append(stop); }
      if (result.status === 'running') checkTimer = setTimeout(() => showCheck().catch(report), 1000);
    }
  }
  function download(text, path) {
    const url = URL.createObjectURL(new Blob([text], {type: 'text/plain;charset=utf-8'})), link = document.createElement('a');
    link.href = url; link.download = path.split('/').pop(); link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function versions(recovery = false) {
    await flush(); const state = await refresh(), aside = find('.code-versions'); aside.hidden = false;
    aside.innerHTML = `<header><b>${recovery ? '中断的草稿' : '保存的版本'}</b><button data-do="hide-versions">×</button></header><p>${recovery ? '先查看内容；恢复后仍需保存项目。' : '只记录源码。恢复版本会替换当前项目草稿。'}</p>`;
    for (const row of recovery ? state.recoveries : state.history) {
      const button = document.createElement('button'); button.className = 'code-version';
      button.textContent = recovery ? new Date(row.time * 1000).toLocaleString() + ' · ' + row.files.join(', ') : row.commit.slice(0, 8) + ' · ' + new Date(row.time).toLocaleString();
      aside.append(button);
      button.onclick = async () => { try {
        const old = recovery ? await api('code/recovery?id=' + encodeURIComponent(row.id)) : await api(`code/version?commit=${row.commit}&path=${encodeURIComponent(active)}`);
        aside.querySelector('.code-compare')?.remove();
        const box = document.createElement('div'); box.className = 'code-compare';
        const title = document.createElement('b'); title.textContent = recovery ? '旧草稿内容' : active + ' · 此版本';
        const pre = document.createElement('pre'); pre.textContent = recovery ? Object.entries(old.contents).map(([name, text]) => '--- ' + name + ' ---\n' + (text ?? '[已删除]')).join('\n\n') : old.text;
        const restore = document.createElement('button'); restore.textContent = recovery ? '恢复这份草稿' : '恢复整个项目到此版本';
        restore.onclick = async () => { if (!confirm('当前未保存的修改将被替换。继续恢复？')) return; try {
          await request(recovery ? 'recover' : 'restore', recovery ? {id: row.id} : {commit: row.commit});
          buffers.clear(); await refresh(true); kick(); status('已恢复到草稿 · 保存后生效');
        } catch (error) { report(error); } };
        box.append(title, pre, restore); aside.append(box);
      } catch (error) { report(error); } };
    }
    if (!(recovery ? state.recoveries : state.history).length) aside.insertAdjacentHTML('beforeend', '<p>暂无记录</p>');
  }
  const actions = {
    close, save, history: () => versions(), recoveries: () => versions(true), 'hide-versions': () => { find('.code-versions').hidden = true; },
    upload: () => find('input[type=file]').click(),
    async new() { const path = prompt('项目内的文件名，例如 helpers.py'); if (!path) return; await flush(); await request('write', {path, text: '', revision: null}); await refresh(); await select(path); },
    async reload() { if (dirty() && !confirm('重新读取会放弃浏览器内还未暂存的输入。可先下载当前文件。继续？')) return; buffers.clear(); await refresh(true); status('已重新读取草稿'); },
    download: () => { const row = buffers.get(active); if (row) download(row.text, active); },
    async diagnostics() { await flush(); const data = await request('diagnostics'); paintDiagnostics(data.diagnostics); status(data.diagnostics.length ? `发现 ${data.diagnostics.length} 个问题` : '语法检查通过 · 未执行代码'); },
    async check() { await run('check'); }, async smoke() { await run('smoke'); },
    async stop() { await request('cancel'); await showCheck(); }
  };
  async function run(operation) { await flush(); paintDiagnostics([]); const data = await request('run', {operation}); if (data.diagnostics?.length) { paintDiagnostics(data.diagnostics); status('先修复语法错误', true); } else { await showCheck(); } }
  panel.onclick = event => {
    const action = event.target.closest('[data-do]'), file = event.target.closest('[data-file]'), error = event.target.closest('[data-error]');
    Promise.resolve().then(() => action ? actions[action.dataset.do]?.() : file ? select(file.dataset.file) : error ? select(diagnostics[error.dataset.error].path, diagnostics[error.dataset.error].line) : null).catch(report);
  };
  find('input[type=file]').onchange = async event => { try {
    const input = event.target, uploads = [...input.files]; input.value = ''; if (!uploads.length) return;
    await flush();
    const overwrite = uploads.some(file => files.some(row => row.path === file.name)) || uploads.some(file => file.name.endsWith('.zip'));
    if (overwrite && !confirm('上传会替换同名文件的草稿。继续？')) return;
    if (uploads.length === 1 && uploads[0].name.endsWith('.zip')) {
      if (uploads[0].size > 16 * 1024 * 1024) throw new Error('ZIP 最大 16 MiB');
      const bytes = new Uint8Array(await uploads[0].arrayBuffer()); let text = ''; for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
      await request('upload', {zip: btoa(text), overwrite});
    } else {
      if (uploads.some(file => file.size > 1024 * 1024)) throw new Error('单文件最大 1 MiB');
      await request('upload', {files: await Promise.all(uploads.map(async file => ({path: file.name, text: await file.text()}))), overwrite});
    }
    buffers.clear(); await refresh(true); status('上传已放入草稿 · 检查后保存项目');
  } catch (error) { report(error); } };
  panel.addEventListener('dragover', event => { event.stopPropagation(); event.preventDefault(); });
  panel.addEventListener('drop', event => { event.stopPropagation(); event.preventDefault(); status('请用“上传代码 / ZIP”选择文件'); });
  addEventListener('beforeunload', event => { if (dirty()) { event.preventDefault(); event.returnValue = ''; } });
  return {
    get visible() { return !panel.hidden; }, get dirty() { return dirty(); },
    // path: the file (default: the one open last, else policy.py); symbol: a class or def in it to show.
    async open(path, symbol) {
      path = path || active || 'policy.py';
      if (!panel.hidden) return select(path, await lineOf(path, symbol));
      const state = await api('code/state'); if (workspace !== state.workspace) { buffers.clear(); active = null; workspace = state.workspace; }
      project = (await api('ui/state')).project; find('.code-project').textContent = project; panel.hidden = false;
      const validation = await request('diagnostics'); paintDiagnostics(validation.diagnostics);
      classes = (await api('code/types')).classes; await refresh(); await select(path, await lineOf(path, symbol)); await showCheck();
    },
    flush, close,
    async afterAction() { buffers.clear(); if (!panel.hidden) await refresh(true); },
    projectChanged(id) { if (workspace && id !== workspace) { clearTimeout(timer); clearTimeout(checkTimer); panel.hidden = true; buffers.clear(); workspace = null; active = null; } }
  };
}
