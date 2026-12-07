// The scene editor's interface (tools/editor_ui/app.css): a top bar, the scene tree on the left, the selection's
// properties on the right (the scene's when nothing is selected), view tools over the canvas. Injected into
// viser's page by Editor._start_app; viser keeps the 3D view. Data and edits go to the editor through
// /api/outliner/ (tree), /api/ui/ (top bar, properties) and /api/import/ (files brought in); only the panels'
// arrangement is kept here.
(() => {
  if (document.getElementById('rl-app')) return;
  const API = document.getElementById('rl-app-js').dataset.api;
  const esc = text => String(text ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const svg = body => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
  const ICON = {
    robot: '<rect x="6" y="5" width="12" height="9" rx="2"/><path d="M9 18h6M12 14v4M9.5 9h.01M14.5 9h.01M12 2v3"/>',
    box: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
    mountain: '<path d="M3 20l6-10 4 6 3-4 5 8z"/>', radar: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 12l6-6"/>',
    bulb: '<path d="M9 17h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9V17h7v-3.1A6 6 0 0 0 12 3z"/>',
    'stack-2': '<path d="M12 4l8 4-8 4-8-4z"/><path d="M4 12l8 4 8-4M4 16l8 4 8-4"/>',
    'map-pin': '<circle cx="12" cy="10" r="3"/><path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/>',
    camera: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.2"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    sim: '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5c3 3.2 3 13.8 0 17M12 3.5c-3 3.2-3 13.8 0 17"/>',
    joint: '<circle cx="12" cy="12" r="3"/><path d="M12 3v6M12 15v6"/>', slide: '<path d="M12 4v16M8 8l4-4 4 4M8 16l4 4 4-4"/>',
  };
  const I = {
    caret: svg('<path d="M9 6l6 6-6 6"/>'),
    expand: svg('<path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/>'),
    magnet: svg('<path d="M6 3v8a6 6 0 0 0 12 0V3h-4v8a2 2 0 0 1-4 0V3zM6 7h4M14 7h4"/>'),
    drop: svg('<path d="M12 3v11M7 9l5 5 5-5M4 20h16"/>'), open: svg('<path d="M14 4h6v6M20 4l-9 9M18 14v6H4V6h6"/>'), left: svg('<path d="M15 6l-6 6 6 6"/>'), right: svg('<path d="M9 6l6 6-6 6"/>'),
    eye: svg('<path d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.6"/>'),
    eyeOff: svg('<path d="M3 3l18 18M10.6 6.1A9.7 9.7 0 0 1 12 6c6 0 9.5 6 9.5 6a17 17 0 0 1-3 3.7M6.6 6.6C4 8.3 2.5 12 2.5 12S6 18 12 18c1.6 0 3-.4 4.3-1"/>'),
    lock: svg('<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>'),
    pointer: svg('<path d="M6 3l12 9-5.5 1.2L16 20l-2.6 1.2-3.3-6.7L6 18z"/>'),
    render: svg('<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.2"/>'),
    renderOff: svg('<path d="M3 3l18 18M8 5h7l2 3h3v10M17 19H4V8h3"/><path d="M9.8 10.9a3.2 3.2 0 0 0 4.3 4.3"/>'),
    dynamic: svg('<circle cx="12" cy="7.5" r="4"/><path d="M12 14v7M8.5 17.5L12 21l3.5-3.5"/>'),
    kinematic: svg('<rect x="3" y="8" width="10" height="9" rx="1.5"/><path d="M16 12.5h5M18.5 10l2.5 2.5-2.5 2.5"/>'),
    fixed: svg('<circle cx="12" cy="4.5" r="1.6"/><path d="M12 6v14M8 9h8M5 13a7 7 0 0 0 14 0"/>'),
    static: svg('<rect x="3" y="6" width="18" height="12" rx="1"/><path d="M3 12h18M9 6v6M15 12v6"/>'),
    link: svg('<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>'),
    motion: svg('<path d="M4 17c4 0 4-10 8-10s4 10 8 10"/>'),
    move: svg('<path d="M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3"/>'),
    rotate: svg('<path d="M20 12a8 8 0 1 1-2.3-5.7M20 4v4h-4"/>'),
    scale: svg('<path d="M4 20V14M4 20h6M4 20l7-7M20 4h-6M20 4v6M20 4l-7 7"/>'),
    undo: svg('<path d="M9 14L4 9l5-5"/><path d="M4 9h10a6 6 0 0 1 0 12h-3"/>'), redo: svg('<path d="M15 14l5-5-5-5"/><path d="M20 9H10a6 6 0 0 0 0 12h3"/>'),
    play: svg('<path d="M7 4l13 8-13 8z"/>'), focus: svg('<circle cx="12" cy="12" r="3"/><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/>'),
    trash: svg('<path d="M4 7h16M10 11v6M14 11v6M5 7l1 13h12l1-13M9 7V4h6v3"/>'), x: svg('<path d="M6 6l12 12M18 6L6 18"/>'),
    chev: svg('<path d="M6 9l6 6 6-6"/>'), code: svg('<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/>'), scene: svg('<path d="M3 20h18M6 20V10l6-5 6 5v10"/>'),
    target: svg('<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>'),
    network: svg('<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="19" cy="12" r="2"/><path d="M7 6.8l10 4.4M7 17.2l10-4.4"/>'),
    plus: svg('<path d="M12 5v14M5 12h14"/>'), upload: svg('<path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>'),
    search: svg('<circle cx="11" cy="11" r="6"/><path d="M20 20l-4.5-4.5"/>'), check: svg('<path d="M5 12.5l4.5 4.5L19 7.5"/>'),
    image: svg('<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M4 18l5-5 4 4 3-3 4 4"/>'),
    sun: svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
    cube: svg('<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>'),
    panel: svg('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>'),
    panelLeft: svg('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/>'),
    log: svg('<path d="M5 4h14a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1h-8l-4 3v-3H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/><path d="M8 9h8M8 12.5h5"/>'),
    more: svg('<circle cx="5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/><circle cx="19" cy="12" r="1.3"/>'),
  };
  const MODES = [['joint_position', '位置'], ['joint_velocity', '速度'], ['joint_effort', '力矩'], ['none', '不控制']];
  const ROLE = {planner: 'Planner', executor: 'Executor'};
  // Policy layers as the editor names and colours them (role_labels): {role: {label, slot}}; slot picks the colour.
  let ROLES = {};
  const roleName = role => (ROLES[role] && ROLES[role].label) || ROLE[role] || role;
  const roleVar = role => `var(--rl-${(ROLES[role] && ROLES[role].slot) || role}, #8a919c)`;
  const roleMark = role => (ROLES[role] && ROLES[role].mark) || roleName(role)[0].toUpperCase();
  const KINDS = [['object', '物体'], ['robot', '机器人'], ['scene', '场景']];
  const short = label => String(label || '').replace(/^根部/, '').replace(/（绝对值）/, '').replace(/^坐标系(位置|朝向)（(.+)）$/, '$2 $1');
  // "宽度（像素）" -> name, the unit shown in the field, the whole text for the tooltip.
  const UNITS = {'像素': 'px', '米': 'm', '秒': 's', '度': '°'};
  function splitLabel(label) {
    const m = /^(.*?)（(.*)）$/.exec(label || '');
    if (!m) return [label || '', '', label || ''];
    const first = m[2].split(/[，,；]/)[0].trim(), unit = UNITS[first] || first;
    return [m[1].trim(), unit.length <= 4 ? unit : '', label];
  }
  const baseName = path => String(path || '').replace(/^world\//, '');
  const KEY_LABELS = {resolution: '间距', size: '范围'};  // keys inside a parameter table (a scan grid)

  document.body.insertAdjacentHTML('beforeend', `<div id="rl-app">
    <header id="rl-top">
      <button class="brand" id="rl-brand" title="主页：新建或打开项目">RLinf</button><button class="project" id="rl-project"></button>
      <span class="grow"></span><nav id="rl-steps"></nav><span class="grow"></span>
      <button id="rl-problem" hidden>⚠ 后端不接受当前场景</button>
      <button class="rl-icon rl-side" id="rl-side-left" title="显示 / 收起左栏（T）">${I.panelLeft}</button>
      <button class="rl-icon rl-side" id="rl-side-right" title="显示 / 收起右栏（N）">${I.panel}</button>
      <button class="rl-icon" id="rl-preview" title="复制仿真预览命令（带当前视角；选中相机时改为看该相机的真实画面）">${I.play}</button>
      <button class="rl-icon" id="rl-log" title="消息：提示和错误都留在这里，可展开看详细输出">${I.log}</button>
      <button class="rl-icon" id="rl-undo" title="撤回 Ctrl+Z">${I.undo}</button>
      <button class="rl-icon" id="rl-redo" title="重做 Ctrl+Shift+Z">${I.redo}</button>
      <button id="rl-discard" hidden title="放弃全部未保存的修改，回到上次保存的状态（可撤回）">放弃修改</button>
      <button id="rl-code-open" class="rl-codelink" title="项目代码：task.py、policy.py、train.yaml 和辅助文件（打开上次看的文件）">${I.code}<span>代码</span></button>
      <button id="rl-save" title="保存整个项目（Ctrl+S）">保存</button>
    </header>
    <div id="rl-nav" title="点轴：沿该轴看；拖动：绕视点旋转"></div>
    <div id="rl-tools">
      <button data-gizmo="move" title="移动 G">${I.move}</button><button data-gizmo="rotate" title="旋转 R">${I.rotate}</button>
      <button data-gizmo="scale" title="缩放 S">${I.scale}</button><hr><button data-tool="snap" title="吸附表面：拖动物体时贴着下方表面（桌面、地形）走，松手落稳">${I.magnet}</button>
      <button data-tool="drop" title="落到下方表面 End">${I.drop}</button><button data-tool="focus" title="聚焦 F">${I.focus}</button>
      <hr><span id="rl-cmds"></span>
    </div>
    <aside id="rl-left">
      <input id="rl-filter" type="search" placeholder="筛选" autocomplete="off">
      <div id="rl-reads"></div>
      <div id="rl-tree"></div>
      <div id="rl-adds">
        <button id="rl-add" title="资产架 Shift+A">${I.plus}添加</button>
        <button id="rl-import" title="导入自己的文件：URDF、MJCF、USD/USDZ、OBJ、FBX、glTF/GLB、STL、PLY、DAE（或打包的 zip / 文件夹）；也可以直接拖进窗口">${I.upload}导入</button>
      </div>
      <div id="rl-drawer" hidden><div class="bar">添加到场景<span style="flex:1"></span><button class="rl-icon" id="rl-drawer-close">${I.x}</button></div></div>
    </aside>
    <aside id="rl-right"></aside>
    <div class="rl-resize" data-side="left" title="拖动调宽，双击收起"></div>
    <div class="rl-resize" data-side="right" title="拖动调宽，双击收起"></div>
    <div id="rl-train" hidden></div>
    <div id="rl-home" hidden></div>
    <div id="rl-menu" hidden></div>
    <div id="rl-pop" hidden></div>
    <div id="rl-dialog" hidden><div class="box"></div></div>
    <div id="rl-dropzone" hidden><div>${I.upload}<b>松开导入</b><span>URDF · MJCF · USD · OBJ · FBX · glTF · STL · PLY · DAE · zip</span></div></div>
    <div id="rl-toast" title="点击查看全部消息"></div>
    <div id="rl-log-panel" hidden></div>
    <div id="rl-jobs" hidden></div>
    <input type="file" id="rl-files" multiple hidden><input type="file" id="rl-folder" webkitdirectory hidden>
  </div><button id="rl-back">返回新界面</button>`);
  const $ = id => document.getElementById(id);

  async function api(path, body) {
    const response = await fetch(API + 'api/' + path, body === undefined ? {} :
      {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    return data;
  }
  let codeWorkspace = null;
  // Every way into the code panel: the top 代码 (the file open last), a card's 代码 (its file), a class or function link
  // (that definition in its file). The cards draw them with codeLink, one look everywhere.
  async function openCode(path, symbol) {
    try {
      if (!codeWorkspace) {
        const style = document.createElement('link'); style.rel = 'stylesheet'; style.href = API + 'ui/code.css'; document.head.append(style);
        const module = await import(API + 'ui/code.js');
        codeWorkspace = module.createWorkspace({api, toast, kick, root: $('rl-app')});
      }
      await codeWorkspace.open(path, symbol);
    } catch (error) { toast(error.message, true); }
  }
  async function act(path, body) {
    try {
      if (codeWorkspace && ['ui/save', 'ui/undo', 'ui/redo'].includes(path)) await codeWorkspace.flush();
      const data = await api(path, body); kick();
      if (codeWorkspace && ['ui/save', 'ui/undo', 'ui/redo', 'ui/reload'].includes(path)) await codeWorkspace.afterAction();
      return data;
    } catch (error) { toast(error.message, true); }
  }
  // Continuous edits (a drag): one request in flight, the latest value next.
  const live = {};
  function sendLive(path, body) {
    const slot = live[path] || (live[path] = {busy: false, next: null});
    if (slot.busy) { slot.next = body; return; }
    slot.busy = true;
    api(path, body).catch(() => {}).finally(() => { slot.busy = false; if (slot.next) { const next = slot.next; slot.next = null; sendLive(path, next); } });
  }
  // The release of a drag: drop the queued preview, wait for the one in flight, then commit (one undo step).
  function finish(path, body) {
    const slot = live[path];
    if (slot) slot.next = null;
    return new Promise(resolve => { const wait = () => (slot && slot.busy ? setTimeout(wait, 15) : resolve()); wait(); }).then(() => act(path, body));
  }
  let toastTimer = null, lastStatus = 0;
  // A toast goes away; every message stays in the list behind the top bar's message button: the editor's own
  // reports (ui/log, with a tool's output as detail) and the page's errors (kept here, for this page).
  const pageLog = [];
  function toast(text, error, fromEditor = false) {
    if (!text) return;
    const t = $('rl-toast'); t.textContent = text; t.className = 'on' + (error ? ' error' : '');
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.className = ''; }, error ? 6000 : 3200);
    if (error && !fromEditor) { pageLog.push({id: 'p' + pageLog.length, time: Date.now() / 1000, text, error: true, detail: ''}); markLog(); }
  }
  let logSeen = 0, logCleared = 0, pageSeen = 0;
  function markLog() {
    const unseen = (ui && ui.last_error > logSeen) || pageLog.length > pageSeen;
    $('rl-log').classList.toggle('alert', !!unseen && $('rl-log-panel').hidden);
  }
  async function openLog() {
    const panel = $('rl-log-panel');
    let messages = [];
    try { messages = (await api('ui/log')).messages; } catch (error) { messages = []; }
    const all = [...messages.filter(m => m.id > logCleared), ...pageLog.filter(m => !m.cleared)]
      .sort((a, b) => b.time - a.time);
    const time = t => new Date(t * 1000).toLocaleTimeString('zh-CN', {hour12: false});
    panel.innerHTML = `<div class="bar"><b>消息</b><span class="grow"></span>
        <button class="rl-link" data-log="clear"${all.length ? '' : ' disabled'}>清空</button><button class="rl-icon sm" data-log="close">${I.x}</button></div>
      <div class="list">${all.length ? all.map((m, i) => `<div class="msg${m.error ? ' error' : ''}">
        <div class="head"><span class="t">${time(m.time)}</span><span class="text">${esc(m.text.replace(/^⚠️\s*/, ''))}</span></div>
        ${m.detail ? `<details><summary>详细输出</summary><pre>${esc(m.detail)}</pre>
          <button class="rl-link" data-log="copy" data-i="${i}">复制</button></details>` : ''}</div>`).join('')
        : '<div class="empty">还没有消息</div>'}</div>`;
    panel.hidden = false;
    panel.onclick = async event => {
      const b = event.target.closest('[data-log]'); if (!b) return;
      if (b.dataset.log === 'close') { panel.hidden = true; }
      else if (b.dataset.log === 'copy') {
        const m = all[+b.dataset.i];
        try { await navigator.clipboard.writeText(`${m.text}\n${m.detail}`); b.textContent = '已复制'; } catch { b.textContent = '复制失败'; }
      } else if (b.dataset.log === 'clear') {
        logCleared = Math.max(logCleared, ...messages.map(m => m.id));
        pageLog.forEach(m => { m.cleared = true; }); openLog();
      }
    };
    logSeen = Math.max(logSeen, (ui && ui.last_error) || 0); pageSeen = pageLog.length;
    markLog();
  }
  $('rl-log').onclick = () => ($('rl-log-panel').hidden ? openLog() : ($('rl-log-panel').hidden = true));
  $('rl-toast').onclick = () => openLog();

  // ------------------------------------------------------------------ dropdowns (one look for every choice)
  // dd() renders a button; the options live here until the panel is drawn again. A long list gets a search box.
  const dds = {};
  let ddCount = 0;
  function dd(options, value, pick, {placeholder = '', scope = 'i', search = options.length > 8, disabled = false} = {}) {
    const id = scope + (++ddCount), current = options.find(o => o[0] === value);
    dds[id] = {options, value, pick, search};
    return `<button class="rl-dd${current ? '' : ' empty'}" data-dd="${id}"${disabled ? ' disabled' : ''} title="${esc(current ? current[2] || current[1] : placeholder)}">
      <span>${esc(current ? current[1] : placeholder)}</span>${I.chev}</button>`;
  }
  const dropScope = scope => { for (const id of Object.keys(dds)) if (id.startsWith(scope)) delete dds[id]; };
  function openDd(button) {
    const entry = dds[button.dataset.dd]; if (!entry) return;
    const pop = $('rl-pop'), rect = button.getBoundingClientRect();
    let active = Math.max(0, entry.options.findIndex(o => o[0] === entry.value));
    const draw = words => {
      const list = entry.options.filter(o => !words || (o[1] + ' ' + o[0]).toLowerCase().includes(words));
      active = Math.min(active, Math.max(0, list.length - 1));
      pop.querySelector('.list').innerHTML = list.map((o, i) => `${o[3] && o[3] !== (list[i - 1] || [])[3] ? `<div class="grp">${esc(o[3])}</div>` : ''}<button data-v="${esc(o[0])}" class="${o[0] === entry.value ? 'on' : ''}${i === active ? ' hot' : ''}"
        title="${esc(o[2] || '')}"><span>${esc(o[1])}</span>${o[0] === entry.value ? I.check : ''}</button>`).join('') || '<div class="none">没有匹配项</div>';
      return list;
    };
    pop.innerHTML = (entry.search ? `<label class="find">${I.search}<input placeholder="搜索"></label>` : '') + '<div class="list"></div>';
    pop.hidden = false;
    pop.style.minWidth = Math.min(rect.width, 320) + 'px';  // a whole-row button does not widen the list
    let list = draw('');
    const place = () => {
      const below = innerHeight - rect.bottom - 8, height = Math.min(pop.scrollHeight, 340);
      pop.style.left = Math.min(rect.left, innerWidth - pop.offsetWidth - 8) + 'px';
      pop.style.top = (below >= height || below > rect.top ? rect.bottom + 4 : rect.top - height - 4) + 'px';
    };
    place();
    pop.querySelector('.on, .hot')?.scrollIntoView({block: 'nearest'});
    const input = pop.querySelector('input');
    const choose = value => { pop.hidden = true; button.focus(); if (value !== undefined && value !== entry.value) entry.pick(value); };
    pop.onclick = e => { const b = e.target.closest('button[data-v]'); if (b) choose(b.dataset.v); };
    pop.onkeydown = e => {
      if (e.key === 'Escape') { e.preventDefault(); choose(); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault(); active = (active + (e.key === 'ArrowDown' ? 1 : -1) + list.length) % Math.max(1, list.length);
        list = draw(input ? input.value.trim().toLowerCase() : ''); pop.querySelector('.hot')?.scrollIntoView({block: 'nearest'});
      } else if (e.key === 'Enter') { e.preventDefault(); if (list[active]) choose(list[active][0]); }
    };
    if (input) { input.oninput = () => { active = 0; list = draw(input.value.trim().toLowerCase()); }; input.focus(); }
    else pop.querySelector('.list button')?.focus();
  }
  document.addEventListener('click', event => {
    const button = event.target.closest('#rl-app .rl-dd');
    if (button && !button.disabled) { event.stopPropagation(); $('rl-pop').hidden && openDd(button); }
  }, true);
  document.addEventListener('mousedown', event => {
    if (!event.target.closest('#rl-pop') && !event.target.closest('.rl-dd')) $('rl-pop').hidden = true;
    if (!event.target.closest('#rl-menu')) $('rl-menu').hidden = true;
    if (!event.target.closest('#rl-log-panel, #rl-log, #rl-toast')) $('rl-log-panel').hidden = true;
  }, true);

  // ------------------------------------------------------------------ top bar
  let ui = null, shownCamera = null;
  function renderTop() {
    codeWorkspace?.projectChanged(ui.workspace);
    if (!ui) return;
    // Another editor process (restarted): viser's reconnect does not bring its scene back, so the page loads
    // afresh, the 3D view and the lists from the new process.
    if (renderTop.boot && ui.boot !== renderTop.boot) { location.reload(); return; }
    renderTop.boot = ui.boot;
    renderJobs();
    $('rl-project').innerHTML = `${esc(ui.project)}${I.chev}`;
    $('rl-save').classList.toggle('dirty', ui.dirty);
    $('rl-discard').hidden = !ui.dirty;
    $('rl-undo').disabled = !ui.undo; $('rl-redo').disabled = !ui.redo;
    $('rl-preview').hidden = !ui.command;
    $('rl-problem').hidden = !ui.problem; $('rl-problem').title = ui.problem || '';
    document.querySelectorAll('#rl-tools [data-gizmo]').forEach(b => b.classList.toggle('on', b.dataset.gizmo === ui.gizmo));
    document.querySelector('#rl-tools [data-tool="snap"]')?.classList.toggle('on', !!ui.snap);
    document.body.classList.toggle('rl-picking', !!ui.picking);
    // An editor restarted under an open page builds viser's panels again: they stay off while the app shows.
    if (ui.classic && !document.body.classList.contains('rl-classic') && !renderTop.classicSent) {
      renderTop.classicSent = true;
      api('ui/classic', {on: false}).finally(() => { renderTop.classicSent = false; });
    }
    if (ui.status && ui.status.id !== lastStatus) {
      if (lastStatus) toast(ui.status.text, ui.status.error, true);
      lastStatus = ui.status.id;
      if (!$('rl-log-panel').hidden) openLog();
    }
    markLog();
    showCamera();
    fitTop();
    window.__rlinfOutline?.(ui.outline || []);  // the patched viser client (the editor page) draws it
    if (ui.parent_choice && ui.parent_choice.id !== renderTop.choice && $('rl-dialog').hidden) {
      renderTop.choice = ui.parent_choice.id;
      refreshInspector().then(() => parentDialog({target: ui.parent_choice.target, body: ui.parent_choice.body}));
    }
  }
  // Additions running in the background (an import converting, a SimReady download): what each does, for how
  // long, and a way to cancel a converter. The same place in the view shows where it will appear.
  function renderJobs() {
    const box = $('rl-jobs'), jobs = ui.jobs || [];
    box.hidden = !jobs.length;
    const clock = t => `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`;
    box.innerHTML = jobs.map(j => `<div class="job"><span class="spin"></span><div class="what"><b>${esc(j.name)}</b>
        <span>${esc(j.message)}</span><div class="rl-bar${j.fraction === null ? ' busy' : ''}"><i style="width:${j.fraction === null ? 100 : Math.round(100 * j.fraction)}%"></i></div></div>
        <span class="t" title="已用时间">${clock(j.seconds)}</span>${j.cancel ? `<button class="rl-link" data-cancel="${esc(j.key)}">取消</button>` : ''}</div>`).join('');
  }
  $('rl-jobs').onclick = event => { const b = event.target.closest('[data-cancel]'); if (b) act('ui/cancel_job', {key: b.dataset.cancel}); };
  function showCamera() {
    const img = $('rl-cam'); if (!img || !ui) return;
    if (shownCamera !== ui.camera) { shownCamera = ui.camera; img.src = `${API}api/ui/camera.jpg?r=${ui.camera}`; }
  }
  $('rl-problem').onclick = () => toast(ui.problem, true);
  $('rl-code-open').onclick = () => openCode();
  document.addEventListener('click', event => {
    const b = event.target.closest('[data-code]');
    if (b) { event.stopPropagation(); openCode(b.dataset.code, b.dataset.symbol); }
  }, true);
  addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') { event.preventDefault(); event.stopImmediatePropagation(); act('ui/save', {}); }
  }, true);
  $('rl-save').onclick = () => act('ui/save', {});
  $('rl-discard').onclick = () => dialog('放弃修改', '<p>放弃全部未保存的修改，回到上次保存的状态？之后仍可撤回。</p>', [
    ['取消', '', closeDialog], ['放弃修改', 'danger', () => { closeDialog(); act('ui/discard', {}); }]]);
  $('rl-undo').onclick = () => act('ui/undo', {});
  $('rl-redo').onclick = () => act('ui/redo', {});
  $('rl-preview').onclick = async () => {
    try { await navigator.clipboard.writeText(ui.command); } catch {
      const area = document.createElement('textarea'); area.value = ui.command; document.body.appendChild(area); area.select(); document.execCommand('copy'); area.remove();
    }
    toast(`已复制：${ui.command}`);
  };
  function classic(on) { document.body.classList.toggle('rl-classic', on); act('ui/classic', {on}); }
  $('rl-back').onclick = () => classic(false);
  $('rl-project').onclick = event => menu(event, [['新建项目…', newProject], ['打开项目…', openProject]], true);
  $('rl-brand').onclick = () => setMain('home');
  // Commands in the bar; when it runs out of room, labels go first, then commands (highest `p` first) move
  // into the ⋯ menu. `on` marks a switch.
  const CMDS = [
    {id: 'import', label: '导入', icon: I.upload, p: 1, title: '导入文件或文件夹（也可以直接拖进窗口）',
     run: event => menu(event, [['导入文件…', () => $('rl-files').click()], ['导入文件夹…', () => $('rl-folder').click()]], true)},
    {id: 'reload', label: '重新加载', icon: I.rotate, p: 5, title: '放弃未保存的修改，重新读取 scene.yaml', run: () => act('ui/reload', {})},
    {id: 'refresh', label: '刷新网格', icon: I.cube, p: 6, title: '在后台重新导出原生网格', run: () => act('ui/refresh_native', {})},
    {id: 'textures', label: '贴图', icon: I.image, p: 3, gap: true, title: '显示导出的贴图与表面颜色',
     on: () => ui.textures, run: () => act('ui/textures', {on: !ui.textures})},
    {id: 'style', label: '简洁风格', icon: I.sun, p: 2, title: '仿 Newton OpenGL 查看器：渐变天空、棋盘地面、主光源阴影；关闭后用 viser 默认的网格与环境光',
     on: () => ui.style === 'newton', run: () => act('ui/style', {style: ui.style === 'newton' ? 'default' : 'newton'})},
  ];
  $('rl-cmds').innerHTML = CMDS.map(c => `<button data-cmd="${c.id}" title="${esc(c.label)}：${esc(c.title)}">${c.icon}</button>`).join('');
  $('rl-cmds').onclick = event => { const b = event.target.closest('[data-cmd]'); if (b) CMDS.find(c => c.id === b.dataset.cmd).run(event); };
  // The steps keep their labels while the bar has room: first the steps not being worked on lose theirs, then all.
  function fitTop() {
    for (const b of $('rl-cmds').children) b.classList.toggle('on', !!(ui && CMDS.find(c => c.id === b.dataset.cmd).on?.()));
    const top = $('rl-top');
    top.classList.remove('compact', 'tight');
    const over = () => top.scrollWidth > top.clientWidth + 1;
    if (over()) top.classList.add('compact');
    if (over()) top.classList.add('tight');
  }
  new ResizeObserver(fitTop).observe($('rl-top'));
  // Side panels: drag the inner edge to resize, double-click it, the bar buttons or T / N to hide; kept per browser.
  const sides = JSON.parse(localStorage.getItem('rl-sides') || '{}');
  const SIDE = {left: [296, 200, 640], right: [316, 220, 680]};
  function layoutSides() {
    for (const side of ['left', 'right']) {
      const [initial, low, high] = SIDE[side], s = sides[side] || {};
      const width = Math.min(Math.max(s.width || initial, low), Math.min(high, innerWidth * .45));
      document.documentElement.style.setProperty(`--rl-${side}`, s.off ? '0px' : width + 'px');
      document.body.classList.toggle(`rl-${side}-off`, !!s.off);
      $(`rl-side-${side}`).classList.toggle('on', !s.off);
    }
    localStorage.setItem('rl-sides', JSON.stringify(sides));
  }
  function toggleSide(side) { sides[side] = {...sides[side], off: !(sides[side] || {}).off}; layoutSides(); }
  $('rl-side-left').onclick = () => toggleSide('left');
  $('rl-side-right').onclick = () => toggleSide('right');
  document.querySelectorAll('.rl-resize').forEach(handle => {
    const side = handle.dataset.side;
    handle.ondblclick = () => toggleSide(side);
    handle.onpointerdown = event => {
      event.preventDefault(); handle.setPointerCapture(event.pointerId); handle.classList.add('drag');
      const move = e => {
        sides[side] = {width: side === 'left' ? e.clientX : innerWidth - e.clientX, off: false};
        layoutSides();
      };
      const up = () => { handle.classList.remove('drag'); handle.removeEventListener('pointermove', move); handle.removeEventListener('pointerup', up); };
      handle.addEventListener('pointermove', move); handle.addEventListener('pointerup', up);
    };
  });
  addEventListener('resize', layoutSides);
  layoutSides();
  // Canvas pixels per CSS pixel: the editor sizes the fixed on-screen gizmo with it (_gizmo_unit).
  setInterval(() => {
    const canvas = [...document.querySelectorAll('canvas')].sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0];
    if (!canvas || !canvas.clientHeight) return;
    const ratio = Math.round(canvas.height / canvas.clientHeight * 100) / 100;
    if (ratio !== fitTop.ratio) { fitTop.ratio = ratio; api('ui/viewport', {pixel_ratio: ratio}).catch(() => { fitTop.ratio = null; }); }
  }, 2000);
  // The axes in the view's corner (drawn by the editor) take clicks and drags: snap to an axis, or orbit.
  (() => {
    const nav = $('rl-nav');
    const nearest = (px, py) => {
      if (!ui || !ui.view) return null;
      const [w, x, y, z] = ui.view;
      const rows = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
      let best = null;
      rows.forEach((row, i) => {  // world axis i in the camera frame: row i of the rotation
        for (const [sign, scale] of [['+', 1.15], ['-', -1]]) {
          const d = Math.hypot(px - row[0] * 26 * scale, py - row[1] * 26 * scale);
          if (d < 14 && (!best || d < best.d)) best = {d, axis: sign + 'xyz'[i]};
        }
      });
      return best && best.axis;
    };
    nav.addEventListener('pointerdown', event => {
      event.preventDefault(); event.stopPropagation(); nav.setPointerCapture(event.pointerId);
      const box = nav.getBoundingClientRect(), start = [event.clientX, event.clientY];
      let last = start, moved = false, owed = [0, 0], busy = false;
      // The pointer moves faster than the view can be sent: what is not sent yet adds up, nothing is dropped.
      const flush = () => {
        if (busy || (!owed[0] && !owed[1])) return;
        const [dx, dy] = owed; owed = [0, 0]; busy = true;
        api('ui/view', {dx, dy}).catch(() => {}).finally(() => { busy = false; requestAnimationFrame(flush); });
      };
      const move = e => {
        if (!moved && Math.hypot(e.clientX - start[0], e.clientY - start[1]) < 3) return;
        moved = true; nav.classList.add('drag');
        owed = [owed[0] + e.clientX - last[0], owed[1] + e.clientY - last[1]]; last = [e.clientX, e.clientY];
        flush();
      };
      const up = e => {
        nav.removeEventListener('pointermove', move); nav.removeEventListener('pointerup', up); nav.classList.remove('drag');
        if (moved) return;
        const scale = 84 / box.width, axis = nearest((e.clientX - box.left) * scale - 42, (e.clientY - box.top) * scale - 42);
        if (axis) act('ui/view', {axis});
      };
      nav.addEventListener('pointermove', move); nav.addEventListener('pointerup', up);
    });
  })();
  $('rl-tools').onclick = event => {
    const b = event.target.closest('button'); if (!b) return;
    if (b.dataset.gizmo) act('ui/gizmo', {mode: b.dataset.gizmo});
    else if (b.dataset.tool === 'snap') act('ui/snap', {on: !(ui && ui.snap)});
    else if (b.dataset.tool === 'drop') act('ui/drop', {});
    else act('ui/focus', {});
  };

  // The patched viewer's scale handles (tools/viser_client): factors since the drag started, sent as they come.
  window.__rlinfScale = (factors, phase) => {
    if (phase === 'update') sendLive('ui/gizmo_scale', {factors, phase});
    else if (phase === 'end') finish('ui/gizmo_scale', {factors: null, phase});
    else act('ui/gizmo_scale', {factors, phase});
  };

  // ------------------------------------------------------------------ dialogs (import, projects)
  function dialog(title, body, actions, onOpen) {
    const box = $('rl-dialog').querySelector('.box');
    box.classList.remove('wide', 'pick');
    box.innerHTML = `<h3>${esc(title)}<button class="rl-icon" data-close>${I.x}</button></h3><div class="content">${body}</div>
      <div class="actions">${actions.map(([label, kind], i) => `<button data-a="${i}" class="${kind || ''}">${esc(label)}</button>`).join('')}</div>`;
    $('rl-dialog').hidden = false;
    box.onclick = e => {
      if (e.target.closest('[data-close]')) return closeDialog();
      const b = e.target.closest('[data-a]'); if (b && !b.disabled) actions[+b.dataset.a][2](box);
    };
    onOpen && onOpen(box);
  }
  // The server says what deleting the selection also changes (sensors, observations, control); delete on confirm.
  const inline = text => esc(text).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`(.+?)`/g, '<code>$1</code>');
  async function confirmDelete() {
    let plan;
    try { plan = await api('ui/delete'); } catch (error) { return toast(error.message, true); }
    dialog(plan.paths.length > 1 ? `删除 ${plan.paths.length} 个实体` : '删除实体',
      `<div class="rl-notes">${plan.lines.map(line => `<p>${inline(line)}</p>`).join('')}</div>`,
      [['取消', '', closeDialog], ['删除', 'danger', () => { closeDialog(); act('ui/delete', {paths: plan.paths}); }]],
      box => box.querySelector('.danger').focus());
  }
  const closeDialog = () => {
    $('rl-dialog').hidden = true; dropScope('g');
    if (ui && ui.start) { ui.start = false; api('ui/start_done', {}).catch(() => {}); }  // the start screen, closed
    if (ui && ui.parent_choice) api('ui/parent_choice', {}).catch(() => {});  // a pick in the view, not taken
  };
  // Esc closes what is open over the page (a dialog, a list, a menu, a pick) and stops there: viser's own
  // Esc would also clear the selection.
  addEventListener('keydown', event => {
    if (event.target.closest?.('#rl-code') || event.key !== 'Escape') return;
    const open = !$('rl-dialog').hidden || !$('rl-pop').hidden || !$('rl-menu').hidden || (ui && ui.picking);
    if (!open) return;
    event.stopImmediatePropagation(); event.preventDefault();
    if (!$('rl-pop').hidden) { $('rl-pop').hidden = true; return; }
    $('rl-menu').hidden = true;
    if (!$('rl-dialog').hidden) closeDialog();
    else if (ui && ui.picking) setPicking(false);
  }, true);
  // Delete asks in the app's dialog; viser's own Delete command would open its own confirmation too.
  addEventListener('keydown', event => {
    if (!['Delete', 'Backspace'].includes(event.key) || event.target.matches?.('input, textarea, select, [contenteditable]')) return;
    event.stopImmediatePropagation(); event.preventDefault();
    if ($('rl-dialog').hidden && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey) confirmDelete();
  }, true);
  $('rl-dialog').addEventListener('mousedown', e => { if (e.target.id === 'rl-dialog') closeDialog(); });

  // Unsaved edits before something that needs the project on disk: 取消 / 不保存 / 保存 -> null | 'discard' | 'save'.
  // What 不保存 means is the caller's (leave the project: drop the edits; train: the version last saved).
  function settleUnsaved(what, without) {
    const dirty = (ui && ui.dirty) || (training && training.dirty) || codeWorkspace?.dirty;
    if (!dirty) return Promise.resolve('clean');
    return new Promise(resolve => dialog('有未保存的修改', `<p>${what}之前，要保存这些修改吗？</p>
      <p class="rl-hint">不保存：${without}</p>`, [
      ['取消', '', () => { closeDialog(); resolve(null); }],
      ['不保存', '', () => { closeDialog(); resolve('discard'); }],
      ['保存', 'primary', async () => { closeDialog(); resolve(await act('ui/save', {}) ? 'save' : null); }]]));
  }
  const LEAVE = '修改会丢掉（之前保存的内容不变）';
  // A project was created or opened (from a dialog or the home page): its scene, the home page gone.
  function enterProject() {
    kick(); if (ui) ui.start = false;
    guide = null; stepOn = 'scene'; setMain('scene');
  }
  // A project name not taken yet: my_scene, my_scene_2, ...
  function freeName(data) {
    const taken = new Set((data.projects || []).map(item => item.name));
    let name = 'my_scene';
    for (let n = 2; taken.has(name); n++) name = `my_scene_${n}`;
    return name;
  }
  async function newProject() {
    const data = await api('ui/projects');
    let template = data.templates[0][0];
    const name = freeName(data);
    dialog('新建项目', `<div class="rl-field"><span class="rl-lbl">名称</span><input id="rl-np-name" value="${name}" spellcheck="false"></div>
      <div class="rl-field"><span class="rl-lbl">模板</span><span id="rl-np-template"></span></div>
      <p class="rl-dialog-error" id="rl-np-error" hidden></p>`,
      [['取消', '', closeDialog], ['新建', 'primary', async () => {
        // Said in the dialog itself: a toast would sit behind it.
        const error = $('rl-np-error'), name = $('rl-np-name').value.trim();
        closeDialog();
        const settled = await settleUnsaved('新建项目', LEAVE);
        if (!settled) return;
        try { await api('ui/new_project', {name, template, discard: settled === 'discard'}); enterProject(); }
        catch (failure) { toast(failure.message, true); }
      }]], box => {
        const slot = () => { $('rl-np-template').innerHTML = dd(data.templates, template, v => { template = v; slot(); }, {scope: 'g'}); };
        slot(); box.querySelector('input').select();
      });
  }
  // Opened without a project (run.sh edit): the home page (showHome) starts or opens one.
  let startShown = false;
  async function openProject() {
    const data = await api('ui/projects');
    let chosen = null;
    // Pick one, then 打开 (or double-click it); what goes wrong is said in the dialog, where a toast would be hidden.
    const open = async () => {
      if (!chosen) return;
      closeDialog();
      const settled = await settleUnsaved('打开其他项目', LEAVE);
      if (!settled) return;
      try { await api('ui/open_project', {path: chosen, discard: settled === 'discard'}); enterProject(); }
      catch (failure) { toast(failure.message, true); }
    };
    dialog('打开项目', `<label class="find">${I.search}<input id="rl-op-find" placeholder="搜索项目"></label><div class="rl-list" id="rl-op-list"></div>
      <p class="rl-dialog-error" id="rl-op-error" hidden></p>`,
      [['取消', '', closeDialog], ['打开', 'primary', open]], box => {
        const button = [...box.querySelectorAll('.actions button')].pop();
        const sync = () => { button.disabled = !chosen; };
        const draw = words => { $('rl-op-list').innerHTML = data.projects.filter(p => !words || p.name.toLowerCase().includes(words))
          .map(p => `<button data-path="${esc(p.path)}" class="${p.current ? 'current' : ''}${p.path === chosen ? ' on' : ''}"${p.current ? ' disabled' : ''}>
            ${svg(ICON.folder)}<span>${esc(p.name)}</span>${p.current ? '<i>当前</i>' : ''}</button>`).join(''); };
        draw(''); sync();
        $('rl-op-find').oninput = e => draw(e.target.value.trim().toLowerCase());
        $('rl-op-find').focus();
        $('rl-op-list').onclick = e => { const b = e.target.closest('button[data-path]'); if (!b || b.disabled) return;
          chosen = b.dataset.path; $('rl-op-error').hidden = true; draw($('rl-op-find').value.trim().toLowerCase()); sync(); };
        $('rl-op-list').ondblclick = e => { const b = e.target.closest('button[data-path]'); if (b && !b.disabled) { chosen = b.dataset.path; open(); } };
      });
  }

  // ------------------------------------------------------------------ the home page
  // Start a project from a template (or a scanned map), or open one: cards with what each has (its robots, trained
  // weights, layers), its last run and a picture of it when a run recorded one. Shown when the editor opens without
  // a project, and from the project menu.
  let home = null, homeTemplate = 'go2_reach', homeFind = '';
  const SCAN_MAP_TEMPLATE = false;  // 导入扫描地图: hidden from 新建项目 until the scanned-map workflow is finished
  const ROBOT_NAMES = {go2: 'Go2 机器狗', piper_x: 'Piper X 机械臂', piper: 'Piper 机械臂', franka: 'Franka 机械臂', franka_panda: 'Franka 机械臂', m20: 'M20'};
  const robotsOf = card => [...new Set(card.robots || [])].map(r => ROBOT_NAMES[r] || r).join(' + ');
  const TEMPLATE_TITLES = {blank: '空白场景', go2_reach: '机器狗到达目标', piper_pick: '机械臂抓方块',
    go2_piper_wholebody: '狗背机械臂全身控制', go2_goal: '机器狗到达目标（从头训练）', planner_executor: '机器狗两层策略', map: '导入扫描地图'};
  async function showHome(open) {
    $('rl-home').hidden = !open;
    $('rl-app').classList.toggle('home', open);
    renderSteps();
    if (!open) return;
    try { home = await api('ui/home'); } catch (error) { home = {projects: [], templates: []}; }
    if (!home.templates.some(item => item.name === homeTemplate)) homeTemplate = (home.templates[1] || home.templates[0] || {}).name;
    renderHome();
  }
  function cardPicture(card) {
    const robots = robotsOf(card);
    return card.thumbnail ? `<img src="${API}api/ui/thumb?project=${encodeURIComponent(card.name)}" alt="">`
      : `<div class="ph">${card.name === 'map' ? I.upload : card.name === 'blank' ? I.plus : I.cube}<span>${esc(robots)}</span></div>`;
  }
  function renderHome() {
    const taken = new Set(home.projects.map(item => item.name));
    let name = $('rl-hm-name') ? $('rl-hm-name').value : '';
    if (!name || taken.has(name)) { name = 'my_scene'; for (let n = 2; taken.has(name); n++) name = `my_scene_${n}`; }
    const templates = [...home.templates, ...(SCAN_MAP_TEMPLATE ? [{name: 'map', label: '从空白场景开始，导入点云或 3D 高斯扫描的地图', robots: []}] : [])];
    const tags = card => [card.weights ? '<i class="ok">带权重</i>' : '', card.layers > 1 ? `<i>${card.layers} 层</i>` : ''].join('');
    const tpl = templates.map(card => `<button class="rl-hcard tpl${card.name === homeTemplate ? ' on' : ''}" data-tpl="${esc(card.name)}">
        <div class="pic">${cardPicture(card)}</div><div class="txt"><b>${esc(TEMPLATE_TITLES[card.name] || card.name)}</b>
        <span>${esc((card.label || '').replace(/^空白：/, ''))}</span><div class="tags">${robotsOf(card) ? `<i>${esc(robotsOf(card))}</i>` : ''}${tags(card)}</div></div></button>`).join('');
    const words = homeFind.toLowerCase();
    const shown = home.projects.filter(card => !words || card.name.toLowerCase().includes(words));
    const RUN = {done: '完成', failed: '失败', stopped: '已停止', running: '训练中', queued: '训练中', stopping: '停止中'};
    const projects = shown.map(card => {
      const run = card.run;
      const said = run ? `${RUN[run.status] || run.status}${run.success != null ? ` · 成功率 ${(100 * run.success).toFixed(0)}%` : ''}` : '';
      return `<button class="rl-hcard proj${card.current ? ' current' : ''}" data-open="${esc(card.path)}">
        <div class="pic">${cardPicture(card)}</div><div class="txt"><b>${esc(card.name)}</b>
        <span>${esc(robotsOf(card) || '没有机器人')}</span>
        <div class="tags">${said ? `<i class="run ${run.status}">${esc(said)}</i>` : ''}${card.weights ? '<i>带权重</i>' : ''}${card.current ? '<i class="cur">当前</i>' : ''}<em>${whenOf(card.modified)}</em></div></div></button>`;
    }).join('') || '<div class="rl-rnote">没有项目</div>';
    $('rl-home').innerHTML = `<div class="rl-hpage">
      <section class="rl-hnew"><h3>新建项目</h3>
        <div class="rl-hgrid">${tpl}</div>
        <div class="rl-hgo"><label><span>名称</span><input id="rl-hm-name" class="rl-text" value="${esc(name)}" spellcheck="false"></label>
          <span class="grow"></span>${ui && ui.start ? '<button class="rl-btn" data-hm-blank>先看看空白场景</button>' : ''}
          <button class="rl-btn primary" data-hm-create>${I.plus}<span>创建</span></button></div>
        <p class="rl-dialog-error" id="rl-hm-error" hidden></p></section>
      <section class="rl-hlist"><h3>项目<label class="find">${I.search}<input id="rl-hm-find" placeholder="搜索" value="${esc(homeFind)}"></label></h3>
        <div class="rl-hgrid">${projects}</div></section></div>`;
  }
  $('rl-home').addEventListener('click', async event => {
    const button = event.target.closest('button');
    if (!button) return;
    if (button.dataset.tpl) { homeTemplate = button.dataset.tpl; return renderHome(); }
    if (button.dataset.hmBlank !== undefined) { if (ui) ui.start = false; api('ui/start_done', {}).catch(() => {}); return setMain('scene'); }
    if (button.dataset.open) {
      if (button.classList.contains('current')) return setMain(mainTab);
      const settled = await settleUnsaved('打开其他项目', LEAVE);
      if (!settled) return;
      try { await api('ui/open_project', {path: button.dataset.open, discard: settled === 'discard'}); enterProject(); }
      catch (failure) { toast(failure.message, true); }
      return;
    }
    if (button.dataset.hmCreate !== undefined) {
      const name = $('rl-hm-name').value.trim(), error = $('rl-hm-error');
      const settled = await settleUnsaved('新建项目', LEAVE);
      if (!settled) return;
      try {
        await api('ui/new_project', {name, template: homeTemplate === 'map' ? 'blank' : homeTemplate, discard: settled === 'discard'});
        enterProject();
        if (homeTemplate === 'map') setTimeout(() => $('rl-import').click(), 600);
      } catch (failure) { error.textContent = failure.message.replace(/^⚠️\s*/, '').replace(/^'|'$/g, ''); error.hidden = false; }
    }
  });
  $('rl-home').addEventListener('input', event => {
    if (event.target.id !== 'rl-hm-find') return;
    homeFind = event.target.value;
    const caret = event.target.selectionStart; renderHome();
    const input = $('rl-hm-find'); input.focus(); input.setSelectionRange(caret, caret);
  });

  // ------------------------------------------------------------------ the steps
  // The project's steps in the top bar -- scene, robot, task, policy, training -- are the editor's navigation, on every
  // page: each ticked as the project stands (ui/guide reads it; nothing is kept apart), the next one to do in blue, the
  // one being worked on underlined. A step opens what edits it.
  let guide = null, flashed = {}, stepOn = 'scene';  // flashed: the section a step pointed at, marked for a moment
  async function loadGuide() {
    if (loadGuide.at && Date.now() - loadGuide.at < 1500) return;
    loadGuide.at = Date.now();
    try { guide = await api('ui/guide'); } catch (error) { return; }
    renderSteps();
  }
  function renderSteps() {
    const box = $('rl-steps');
    if (!guide) return;
    const current = !$('rl-home').hidden ? null : mainTab === 'train' ? 'train' : stepOn;
    // Three states only: not set (hollow), set (filled, no tick: set is not the same as right), being looked at.
    const html = guide.steps.map((step, index) => `<button class="rl-nstep${step.done ? ' done' : ''}${step.key === current ? ' on' : ''}"
        data-step="${step.key}" title="${esc(step.label + (step.done ? '：已有设置' : '：未设置') + (step.detail ? '，' + step.detail : ''))}"><i>${index + 1}</i><b>${esc(step.label)}</b></button>`).join('<s></s>');
    if (!box.querySelector('.rl-nbar')) box.innerHTML = '<span class="rl-nlist"></span><span class="rl-nbar off"></span>';
    const list = box.querySelector('.rl-nlist');  // replaced as the project changes; the bar stays, to slide
    if (list.dataset.html !== html) { list.innerHTML = html; list.dataset.html = html; fitTop(); }
    placeStepBar();
  }
  // The underline slides from step to step (a transition on its place and width), rather than jumping.
  function placeStepBar() {
    const box = $('rl-steps'), bar = box.querySelector('.rl-nbar'), on = box.querySelector('.rl-nstep.on');
    if (!bar) return;
    bar.classList.toggle('off', !on);
    if (on) { bar.style.left = (on.offsetLeft + 8) + 'px'; bar.style.width = Math.max(on.offsetWidth - 16, 8) + 'px'; }
  }
  new ResizeObserver(() => placeStepBar()).observe($('rl-steps'));
  function focusSection(key) {
    if ((sides.right || {}).off) toggleSide('right');
    folded.delete(key);
    showTab('scene');
    flashed = {key, until: Date.now() + 1200};
    renderInspector();
    const section = document.querySelector(`#rl-right [data-sec="${key}"]`);
    if (section) section.scrollIntoView({block: 'start', behavior: 'smooth'});
  }
  $('rl-steps').addEventListener('click', event => {
    const step = event.target.closest('[data-step]');
    if (step) goStep(step.dataset.step);
  });
  function goStep(key) {
    if (key === 'train') return guide && !guide.project ? $('rl-save').click() : setMain('train');  // a new project trains once saved
    // a second click on the step being worked on (not merely the one shown by default): add to the scene
    const again = mainTab === 'scene' && $('rl-home').hidden && goStep.last === key;
    stepOn = goStep.last = key;
    setMain('scene');
    const robot = guide && guide.steps.find(step => step.key === 'robot');
    if (key === 'scene') { if (again) openDrawer(); else showTab('scene'); }  // a second click: add to the scene
    else if (key === 'robot') {
      if (robot && robot.target && !again) act('outliner/select', {id: 'entity:' + robot.target}).then(() => showTab('object'));
      else openDrawer();
    } else focusSection(key);
    renderSteps();
  }

  // Import: files, a folder or a zip; dropped on the window or chosen. Uploaded file by file (a URDF keeps its
  // meshes beside it), then converted and added by the editor (shared/asset_import.py).
  function guessKind(files) {
    const names = files.map(f => f.path.toLowerCase());
    if (names.some(n => n.endsWith('.urdf') || n.endsWith('.urdf.xacro') || n.endsWith('.mjcf'))) return 'robot';
    const size = files.reduce((sum, f) => sum + f.file.size, 0);
    return size > 80e6 ? 'scene' : 'object';
  }
  const TEXT = /\.(urdf|xacro|xml|mjcf|yaml|yml|mtl|gltf)$/i, TEXT_LIMIT = 2 << 20;  // shared/asset_import.py TEXT_SUFFIXES
  const megabytes = size => size < 1e6 ? `${Math.max(1, Math.round(size / 1e3))} KB` : `${(size / 1e6).toFixed(size > 1e7 ? 0 : 1)} MB`;
  const MAIN = /\.(urdf|urdf\.xacro|xml|mjcf|usd|usda|usdc|usdz|obj|stl|ply|glb|gltf|fbx|dae|off|3mf|blend|abc|zip)$/i;
  // A xacro whose top level only defines macros, properties and arguments describes no robot by itself (lite6.urdf.xacro,
  // used by xarm_device.urdf.xacro): it is not offered as the file to import.
  async function onlyMacros(f) {
    const doc = new DOMParser().parseFromString(await f.file.text(), 'application/xml');
    const top = [...(doc.documentElement ? doc.documentElement.children : [])];
    return !doc.querySelector('parsererror') && top.every(e => /^xacro:(macro|property|include|arg)$/.test(e.tagName));
  }
  async function openImport(files) {
    files = files.filter(f => !/(^|\/)\./.test(f.path));
    if (!files.length) return;
    const macros = new Set();
    for (const f of files.filter(f => /\.xacro$/i.test(f.path) && f.file.size < (2 << 20))) if (await onlyMacros(f)) macros.add(f);
    if (macros.size) files = files.map(f => (macros.has(f) ? {...f, macro: true} : f));
    // What imports by itself from a chosen folder: robot descriptions (URDF, a top-level xacro, an .xml that is a
    // MuJoCo model) and USD files. Several of them (a repository, r1pro.urdf beside r1pro_original.urdf, the same
    // name in two folders) are picked from a tree of the folder.
    const isMjcf = async f => /\.mjcf$/i.test(f.path) || (/\.xml$/i.test(f.path) && !/(^|\/)package\.xml$/i.test(f.path)
      && f.file.size < (8 << 20) && (await f.file.slice(0, 4096).text()).includes('<mujoco'));
    const candidates = [];
    for (const f of files) if (!f.macro && (/\.(urdf|urdf\.xacro|usd|usda|usdc|usdz)$/i.test(f.path) || await isMjcf(f))) candidates.push(f);
    // A robot description first (a ROS package keeps its .urdf.xacro below meshes and launch files), else the shallowest, largest file.
    const rank = f => /\.(urdf|xacro|mjcf|xml)$/i.test(f.path) ? 0 : 1;
    const main = (candidates.length ? candidates : files.filter(f => MAIN.test(f.path) && !f.macro)).sort((a, b) => rank(a) - rank(b)
      || a.path.split('/').length - b.path.split('/').length || a.path.length - b.path.length || b.file.size - a.file.size)[0];
    if (!main) { toast('没有可导入的文件：URDF、MJCF、USD、OBJ、FBX、glTF、STL、PLY、DAE 或 zip', true); return; }
    let kind = guessKind(files), fixed = kind === 'robot';
    let chosen = candidates.length > 1 ? main.path : null;
    const size = files.reduce((sum, f) => sum + f.file.size, 0);
    const labelOf = path => path.split('/').pop().replace(/(\.urdf)?\.[^.]+$/, '');
    const label = labelOf(main.path);
    const isXacro = () => /\.xacro$/i.test(chosen || main.path);
    // From a chosen folder only what the description (or a USD) uses is sent: its text files first, then the files
    // the editor finds it names (api/import/needs). Loose meshes still go together: several make one object.
    const selective = () => files.length > 1 && /\.(urdf|xacro|xml|mjcf|usd|usda|usdc|usdz)$/i.test(chosen || main.path);
    const body = () => `<div class="rl-file">${I.upload}<div><b>${esc(main.path.split('/').pop())}</b>
        <span>${files.length > 1 ? `共 ${files.length} 个文件 · ` : ''}${megabytes(size)}${selective() ? ' · 只上传它用到的' : ''}</span></div></div>
      ${chosen ? `<div class="rl-im-pick"><label class="find">${I.search}<input id="rl-im-find" placeholder="在 ${candidates.length} 个可导入的文件中搜索" spellcheck="false"></label>
        <div class="rl-ftree" id="rl-im-tree"></div></div>` : ''}
      <div class="rl-field" id="rl-im-xacro-line"${isXacro() ? '' : ' hidden'} title="xacro 的参数，写成 名字:=值、用空格分开；不写就用文件里的默认值">
        <span class="rl-lbl">xacro 参数</span><input id="rl-im-xacro" placeholder="如 dof:=7 add_gripper:=true" spellcheck="false"></div>
      <div class="rl-field"><span class="rl-lbl">名称</span><input id="rl-im-name" value="${esc(label)}" spellcheck="false"></div>
      <div class="rl-field"><span class="rl-lbl">类型</span><div class="rl-seg" id="rl-im-kind">${KINDS.map(([k, l]) => `<button data-k="${k}" class="${k === kind ? 'on' : ''}">${l}</button>`).join('')}</div></div>
      <div class="rl-line" id="rl-im-fixed-line"${kind === 'scene' ? ' hidden' : ''}><span class="grow">固定根部（不会倒下）</span><span class="rl-toggle${fixed ? ' on' : ''}" id="rl-im-fixed"></span></div>
      <div class="rl-bar" hidden><i></i></div><p class="rl-im-note" id="rl-im-note"></p>`;
    dialog('导入到场景', body(), [['取消', '', closeDialog], ['导入', 'primary', async box => {
      const go = box.querySelector('[data-a="1"]'); go.disabled = true;
      const bar = box.querySelector('.rl-bar'), fill = bar.querySelector('i'); bar.hidden = false;
      const batch = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => (b % 36).toString(36)).join('');
      const note = text => { $('rl-im-note').textContent = text; };
      const send = async list => {
        const total = list.reduce((sum, f) => sum + f.file.size, 0) || 1;
        let sent = 0;
        for (const f of list) {
          await new Promise((resolve, reject) => {
            const request = new XMLHttpRequest();
            request.open('POST', `${API}api/import/file?batch=${batch}&path=${encodeURIComponent(f.path)}`);
            request.upload.onprogress = e => { fill.style.width = `${100 * (sent + e.loaded) / total}%`; };
            request.onload = () => (request.status === 200 ? resolve() : reject(new Error(JSON.parse(request.responseText || '{}').error || request.statusText)));
            request.onerror = () => reject(new Error('上传中断'));
            request.send(f.file);
          });
          sent += f.file.size;
        }
      };
      const main_ = chosen || main.path, xacro = isXacro() ? $('rl-im-xacro').value.trim() : '';
      try {
        if (selective()) {
          const texts = files.filter(f => TEXT.test(f.path) && f.file.size <= TEXT_LIMIT), first = new Set(texts.map(f => f.path));
          note(`读取描述文件（${texts.length} 个）…`);
          await send(texts);
          note('找出它用到的文件…');
          const {needed} = await api('import/needs', {batch, main: main_, xacro, files: files.map(f => f.path)});
          const wanted = new Set(needed), rest = files.filter(f => wanted.has(f.path) && !first.has(f.path));
          note(`上传用到的 ${rest.length} 个文件（${megabytes(rest.reduce((sum, f) => sum + f.file.size, 0))}，共 ${files.length} 个）…`);
          fill.style.width = '0';
          await send(rest);
        } else await send(files);
        await api('import/finish', {batch, kind, fixed, name: $('rl-im-name').value.trim(), main: chosen || (selective() ? main_ : null), xacro});
        closeDialog(); kick();
      } catch (error) { toast(error.message, true); go.disabled = false; bar.hidden = true; note(''); }
    }]], box => {
      box.querySelector('#rl-im-kind').onclick = e => { const b = e.target.closest('[data-k]'); if (!b) return; kind = b.dataset.k;
        box.querySelectorAll('#rl-im-kind button').forEach(x => x.classList.toggle('on', x === b)); $('rl-im-fixed-line').hidden = kind === 'scene'; };
      $('rl-im-fixed').onclick = e => { fixed = !fixed; e.target.classList.toggle('on', fixed); };
      if (chosen) {
        // The folder as a tree of what imports by itself: folders fold (a chain of single folders is one row),
        // the chosen file is marked; a search lists the matching files with their folders.
        box.classList.add('pick');
        const root = {dirs: new Map(), files: []};
        for (const f of candidates) {
          let node = root;
          const parts = f.path.split('/');
          for (const part of parts.slice(0, -1)) {
            if (!node.dirs.has(part)) node.dirs.set(part, {dirs: new Map(), files: [], count: 0});
            node = node.dirs.get(part);
          }
          node.files.push(f.path);
        }
        const count = node => (node.count = node.files.length + [...node.dirs.values()].reduce((n, d) => n + count(d), 0));
        count(root);
        const open = new Set();
        const reveal = path => { const parts = path.split('/'); for (let i = 1; i < parts.length; i++) open.add(parts.slice(0, i).join('/')); };
        if (candidates.length <= 15) candidates.forEach(f => reveal(f.path)); else reveal(chosen);
        const tag = path => /\.xacro$/i.test(path) ? 'xacro' : /\.urdf$/i.test(path) ? 'URDF' : /\.usd[acz]?$/i.test(path) ? 'USD' : 'MJCF';
        const fileRow = (path, depth, shown) => `<div class="f${path === chosen ? ' on' : ''}" data-file="${esc(path)}" style="padding-left:${8 + depth * 14}px"
            title="${esc(path)}"><span class="t">${tag(path)}</span>${shown}</div>`;
        const rows = (node, prefix, depth) => {
          const out = [];
          for (const [name, child] of [...node.dirs].sort((a, b) => a[0].localeCompare(b[0]))) {
            let label = name, path = prefix + name, inner = child;
            while (inner.dirs.size === 1 && !inner.files.length) {  // a/b/c: one row for a chain of single folders
              const [next, deeper] = [...inner.dirs][0];
              label += '/' + next; path += '/' + next; inner = deeper;
            }
            const on = open.has(path);
            out.push(`<div class="d" data-dir="${esc(path)}" style="padding-left:${8 + depth * 14}px"><span class="caret${on ? ' open' : ''}">${I.caret}</span>
              ${svg(ICON.folder)}<span class="n">${esc(label)}</span><i>${inner.count}</i></div>`);
            if (on) out.push(...rows(inner, path + '/', depth + 1));
          }
          for (const path of node.files.sort()) out.push(fileRow(path, depth, esc(path.split('/').pop())));
          return out;
        };
        const draw = () => {
          const words = $('rl-im-find').value.trim().toLowerCase();
          $('rl-im-tree').innerHTML = words
            ? candidates.filter(f => f.path.toLowerCase().includes(words)).map(f => fileRow(f.path, 0,
                `${esc(f.path.split('/').pop())}<em>${esc(f.path.split('/').slice(0, -1).join('/'))}</em>`)).join('') || '<div class="none">没有匹配的文件</div>'
            : rows(root, '', 0).join('');
          $('rl-im-tree').querySelector('.f.on')?.scrollIntoView({block: 'nearest'});
        };
        const pick = path => {
          const name = $('rl-im-name');  // the name follows the file, unless typed
          if (name.value.trim() === labelOf(chosen)) name.value = labelOf(path);
          chosen = path;
          box.querySelector('.rl-file b').textContent = path.split('/').pop();
          $('rl-im-xacro-line').hidden = !isXacro();
          draw();
        };
        $('rl-im-tree').onclick = e => {
          const dir = e.target.closest('[data-dir]'), file = e.target.closest('[data-file]');
          if (dir) { open.has(dir.dataset.dir) ? open.delete(dir.dataset.dir) : open.add(dir.dataset.dir); draw(); }
          else if (file) pick(file.dataset.file);
        };
        $('rl-im-find').oninput = draw;
        draw();
      }
      $('rl-im-name').select();
    });
  }
  const picked = input => openImport([...input.files].map(file => ({file, path: file.webkitRelativePath || file.name})));
  $('rl-files').onchange = e => { picked(e.target); e.target.value = ''; };
  $('rl-folder').onchange = e => { picked(e.target); e.target.value = ''; };
  $('rl-import').onclick = event => menu(event, [['选择文件（可多选或 zip）…', () => $('rl-files').click()], ['选择文件夹（URDF 连同网格）…', () => $('rl-folder').click()]], true);
  async function entries(items) {
    const files = [];
    const walk = async (entry, prefix) => {
      if (entry.isFile) files.push({file: await new Promise((ok, no) => entry.file(ok, no)), path: prefix + entry.name});
      else if (entry.isDirectory) {
        const reader = entry.createReader();
        for (;;) { const batch = await new Promise((ok, no) => reader.readEntries(ok, no)); if (!batch.length) break;
          for (const child of batch) await walk(child, prefix + entry.name + '/'); }
      }
    };
    for (const entry of items.map(item => item.webkitGetAsEntry && item.webkitGetAsEntry()).filter(Boolean)) await walk(entry, '');
    return files;
  }
  let dragDepth = 0;
  const external = e => [...(e.dataTransfer?.types || [])].includes('Files');
  addEventListener('dragenter', e => { if (external(e)) { dragDepth++; $('rl-dropzone').hidden = false; } });
  addEventListener('dragleave', e => { if (external(e) && --dragDepth <= 0) { dragDepth = 0; $('rl-dropzone').hidden = true; } });
  addEventListener('dragover', e => { if (external(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  addEventListener('drop', async e => {
    if (!external(e)) return;
    e.preventDefault(); dragDepth = 0; $('rl-dropzone').hidden = true;
    openImport(await entries([...e.dataTransfer.items]));
  });

  // ------------------------------------------------------------------ menus (the tree and the 3D view share them)
  function menu(event, items, below, at) {
    event?.preventDefault?.(); event?.stopPropagation?.();
    const box = $('rl-menu');
    box.innerHTML = items.map((item, i) => item === null ? '<hr>' :
      `<button data-i="${i}" class="${item[3] || ''}${item[2] ? ' check' : ''}">${esc(item[0])}${item[4] ? `<kbd>${esc(item[4])}</kbd>` : ''}</button>`).join('');
    box.hidden = false;
    const rect = at || (below ? event.currentTarget.getBoundingClientRect() : {left: event.clientX, bottom: event.clientY});
    box.style.left = Math.min(rect.left, innerWidth - box.offsetWidth - 8) + 'px';
    box.style.top = Math.min(rect.bottom + (below ? 4 : 0), innerHeight - box.offsetHeight - 8) + 'px';
    box.onclick = e => { const b = e.target.closest('button[data-i]'); if (!b) return; box.hidden = true; items[+b.dataset.i][1](); };
  }
  // Sensors added on an entity (at a link when one was clicked): camera, contact, height scan, frame.
  function sensorItems(path, body) {
    return ((ui && ui.sensors) || []).map(([factory, label]) => [`添加${label}${body ? `（${body}）` : ''}`,
      () => act('ui/add_sensor', {factory, target: path, body: body || null})]);
  }
  function entityMenu(r, body) {
    if (String(r.id).startsWith('group:'))
      return [['聚焦', () => act('ui/focus', {}), false, '', 'F'], ['解散组合（保留位置）', () => act('ui/ungroup', {})]];
    const many = tree.rows.filter(x => x.selected && x.id.startsWith('entity:')).length > 1;
    return [['聚焦', () => act('ui/focus', {}), false, '', 'F'], ['落到下方表面', () => act('ui/drop', {}), false, '', 'End'],
      [r.hidden ? '显示' : '隐藏', () => act('ui/hidden', {}), false, '', 'H'],
      ['重命名', () => { const input = $('rl-name'); if (input) { input.focus(); input.select(); } }, false, '', 'F2'], null,
      ['设父物体：点选…', () => setPicking(true), false, '', 'P'], ...(r.note ? [['解除父物体', () => act('ui/parent', {target: null}), false, '', 'Alt+P']] : []),
      ...(many ? [['组成布局组合', () => act('ui/group', {}), false, '', 'Ctrl+G']] : []), null,
      ...(['robot', 'box'].includes(r.icon) ? [...sensorItems(r.id.slice(7), body), null] : []),
      ['删除', confirmDelete, false, 'danger', 'Del']];
  }

  // Right-click on nothing (the 3D view where it hits no entity, the tree's empty space): the same menu everywhere.
  function emptyMenu() {
    const anyHidden = tree.rows.some(r => r.hidden), anySelected = tree.rows.some(r => r.selected);
    return [['添加…', () => openDrawer(), false, '', 'Shift+A'],
      ['导入文件…', () => $('rl-files').click()], ['导入文件夹…', () => $('rl-folder').click()],
      ...(anyHidden || anySelected ? [null] : []),
      ...(anyHidden ? [['全部显示', () => act('ui/unhide_all', {})]] : []),
      ...(anySelected ? [['取消选择', () => act('ui/deselect', {}), false, '', 'Esc']] : [])];
  }

  // ------------------------------------------------------------------ tree
  let tree = {revision: null, rows: [], lens: 'scene', role: null, roles: [], train: null, counts: {}};
  const objects = {};
  const store = (() => { try { return localStorage; } catch { return null; } })();
  const opened = new Set(JSON.parse((store && store.getItem('rl.opened')) || '[]'));
  const saveOpened = () => store && store.setItem('rl.opened', JSON.stringify([...opened]));
  const listed = {}, PAGE = 200;
  const reading = () => tree.lens === 'observe' && tree.role;

  function renderReads() {
    $('rl-reads').innerHTML = tree.roles.map(role => {
      const on = reading() === role;
      return `<button data-role="${role}" class="${on ? 'on' : ''}" style="${on ? `background:${roleVar(role)}` : ''}"
        title="在场景中标出 ${esc(roleName(role))} 读取的物体；右键设为训练"><i style="background:${roleVar(role)}"></i>${esc(roleName(role))}${tree.train === role ? ' 🔥' : ''}<b>${tree.counts[role] || 0}</b></button>`;
    }).join('');
  }
  $('rl-reads').onclick = event => { const b = event.target.closest('button'); if (!b) return;
    act('outliner/lens', reading() === b.dataset.role ? {lens: 'scene'} : {lens: 'observe', role: b.dataset.role}); };
  $('rl-reads').oncontextmenu = event => { const b = event.target.closest('button'); if (!b) return;
    menu(event, [['训练这个组件', () => act('outliner/train', {role: b.dataset.role}), tree.train === b.dataset.role]]); };

  function marks(r) {
    const uses = r.uses || {}, out = [], role = reading();
    if (role) {
      const n = uses[role] || 0;
      if (n) out.push(`<span class="rl-count" style="background:${roleVar(role)}" title="${esc(roleName(role))} 读它的 ${n} 个量">${n}</span>`);
    } else {
      // Which layer reads it, as the initial of its name (P / E, or the layers' own names).
      for (const role of tree.roles) if (uses[role]) out.push(`<span class="rl-reads" style="background:${roleVar(role)}"
        title="${esc(roleName(role))} 读它的 ${uses[role]} 个量">${esc(roleMark(role))}</span>`);
    }
    if (r.mode === 'none') out.push('<span class="rl-mini" title="不受策略控制（control.modes: none）">⊘</span>');
    if (r.note) out.push(`<span class="rl-mini" title="${esc(r.note)}">${I.link}</span>`);
    if (r.motion) out.push(`<span class="rl-mini" title="${esc(r.motion)}">${I.motion}</span>`);
    if (r.changed) out.push('<span class="rl-dot unsaved" title="未保存"></span>');
    return out.join('');
  }
  function switches(r) {
    const sw = [];
    sw.push(r.selectable === null ? '<span class="rl-sw blank"></span>' :
      `<button class="rl-sw${r.selectable ? '' : ' set'}" data-what="selectable" title="${r.selectable ? '视图中可点选；点击锁定' : '已锁定；点击解锁'}">${r.selectable ? I.pointer : I.lock}</button>`);
    sw.push(!r.physics ? '<span class="rl-sw blank"></span>' :
      `<button class="rl-sw${r.physics.mode === 'dynamic' || r.physics.mode === 'static' ? '' : ' set'}" data-what="physics" title="${esc(r.physics.label + '：' + r.physics.hint)}">${I[r.physics.mode]}</button>`);
    sw.push(r.render === null ? '<span class="rl-sw blank"></span>' :
      `<button class="rl-sw${r.render ? '' : ' set'}" data-what="render" title="${r.render ? '出现在相机画面；点击隐藏' : '不出现在相机画面'}">${r.render ? I.render : I.renderOff}</button>`);
    sw.push(`<button class="rl-sw eye${r.hidden ? ' set' : ''}" data-what="hidden" title="编辑器中显示 H">${r.hidden ? I.eyeOff : I.eye}</button>`);
    return sw.join('');
  }
  // Every row with something under it folds: a scene's objects or a robot's links (folded until opened: key
  // `id` / `j:id`), and entities placed under it (a group's members, a camera on a robot; open until folded: `!id`).
  const foldKey = r => r.objects ? r.id : (r.joints && r.joints.length) ? `j:${r.id}` : `!${r.id}`;
  const isOpen = r => { const key = foldKey(r); return key.startsWith('!') ? !opened.has(key) : opened.has(key); };
  function entityRow(r, words, kids) {
    const sub = r.objects || (r.joints && r.joints.length) || kids, key = foldKey(r);
    const caret = sub ? `<span class="caret${isOpen(r) ? ' open' : ''}" data-open="${esc(key)}">${I.caret}</span>` : '<span class="caret none"></span>';
    const dim = r.hidden || (reading() && !(r.uses || {})[reading()]);
    return `<div class="rl-row${r.selected && !r.selected_object && !r.selected_joint ? ' sel' : ''}${r.selected && !r.active ? ' also' : ''}${dim ? ' dim' : ''}"
        data-id="${esc(r.id)}" draggable="true" title="${esc(r.hint || '')}" style="padding-left:${2 + (words.length ? 0 : r.depth) * 14}px">
      ${caret}<span class="ico">${svg(ICON[r.icon] || ICON.box)}</span><span class="name">${esc(r.label)}</span>
      <span class="marks">${marks(r)}</span>${switches(r)}</div>`;
  }
  function jointRows(r, depth) {
    return r.joints.map(j => `<div class="rl-row sub${r.selected_joint === j.name ? ' sel' : ''}" draggable="true" data-joint="${esc(j.name)}" data-link="${esc(j.link)}" data-of="${esc(r.id)}"
        title="${esc(j.name)} → ${esc(j.link)}" style="padding-left:${2 + (depth + j.depth) * 14}px"><span class="caret none"></span>
        <span class="ico">${svg(j.type === 'prismatic' ? ICON.slide : ICON.joint)}</span><span class="name">${esc(j.link)}</span></div>`);
  }
  // A folder opens with `entity|id`; a scene's single top folder starts open and closes with `entity|!id`.
  function objectRow(entity, o, depth, open = false, key = `${entity}|${o.id}`) {
    const folder = o.kind === 'folder', removed = o.excluded || o.removed;
    return `<div class="rl-row obj${o.selected ? ' sel' : ''}${o.hidden ? ' dim' : ''}${removed ? ' removed' : ''}" data-entity="${esc(entity)}" data-object="${esc(o.id)}"
        title="${esc(o.id)}" style="padding-left:${2 + depth * 14}px">
      ${folder ? `<span class="caret${open ? ' open' : ''}" data-open="${esc(key)}">${I.caret}</span>` : '<span class="caret none"></span>'}
      <span class="ico">${svg(ICON[folder ? 'folder' : o.kind === 'light' ? 'bulb' : 'box'])}</span><span class="name">${esc(o.label)}</span>
      ${folder ? `<span class="marks" style="color:var(--rl-mute);font-size:11px">${o.count}</span>` : ''}
      <button class="rl-sw eye${o.hidden ? ' set' : ''}" data-what="hidden">${o.hidden ? I.eyeOff : I.eye}</button></div>`;
  }
  function objectRows(entity, depth, words) {
    const data = objects[entity];
    if (!data) return [];
    if (words.length) return data.rows.filter(o => o.kind !== 'folder' && words.every(w => (o.label + ' ' + o.id).toLowerCase().includes(w)))
                                      .slice(0, 300).map(o => objectRow(entity, o, 1));
    const children = {};
    for (const o of data.rows) (children[o.parent] = children[o.parent] || []).push(o);
    const roots = children[null] || [], out = [];
    const walk = (list, level, removed, parent) => {
      const key = `${entity}|${parent}`, limit = listed[key] || PAGE;
      for (const o of list.slice(0, limit)) {
        const single = level === 0 && roots.length === 1, toggle = `${entity}|${single ? '!' : ''}${o.id}`;
        const open = o.kind === 'folder' && opened.has(toggle) !== single;
        out.push(objectRow(entity, removed ? {...o, removed: true} : o, depth + level, open, toggle));
        if (open) walk(children[o.id] || [], level + 1, removed || o.excluded, o.id);
      }
      if (list.length > limit) out.push(`<div class="rl-row obj more" data-more="${esc(key)}" style="padding-left:${2 + (depth + level) * 14}px">
        <span class="caret none"></span><span class="name">再显示 ${Math.min(PAGE * 5, list.length - limit)}（共 ${list.length - limit}）</span></div>`);
    };
    walk(roots, 0, false, null);
    return out;
  }
  function renderTree() {
    renderReads();
    const words = $('rl-filter').value.trim().toLowerCase().split(/\s+/).filter(Boolean), html = [];
    let folded = null;  // the depth of a folded row: rows below it are hidden
    tree.rows.forEach((r, i) => {
      if (folded !== null && r.depth > folded && !words.length) return;
      folded = null;
      const match = !words.length || words.every(w => (r.label + ' ' + r.id).toLowerCase().includes(w));
      const open = isOpen(r), kids = (tree.rows[i + 1] || {depth: -1}).depth > r.depth;
      let inner = [];
      if (r.objects && (open || (words.length && objects[r.id]))) inner = objectRows(r.id, r.depth + 1, words);
      else if (r.joints && r.joints.length && open) inner = jointRows(r, r.depth + 1);
      if (match || inner.length) html.push(entityRow(r, words, kids), ...inner);
      if (!open && kids) folded = r.depth;
    });
    $('rl-tree').innerHTML = html.join('');
    const sel = $('rl-tree').querySelector('.rl-row.sel');
    if (sel && sel.dataset.id !== renderTree.sel) sel.scrollIntoView({block: 'nearest'});
    renderTree.sel = sel && sel.dataset.id;
    if (dragged) $('rl-tree').querySelector(`.rl-row[data-id="${CSS.escape(dragged)}"]`)?.classList.add('dragging');
  }
  const revealed = {};  // entity row -> the selected object last opened down to
  async function loadTree(force) {
    const data = await api('outliner/state' + (tree.revision === null || force ? '' : `?revision=${tree.revision}`));
    if (!data.rows) return;
    tree = {revision: data.revision, rows: data.rows, lens: data.lens, role: data.role, roles: data.roles || [], train: data.train, counts: data.counts || {}};
    if (data.role_labels) ROLES = data.role_labels;
    const wanted = tree.rows.filter(r => r.objects && (opened.has(r.id) || r.selected_object || $('rl-filter').value.trim()));
    await Promise.all(wanted.filter(r => !objects[r.id] || objects[r.id].revision !== tree.revision).map(async r => {
      try { objects[r.id] = await api('outliner/objects?entity=' + encodeURIComponent(r.id.slice(7))); } catch { delete objects[r.id]; }
    }));
    // A newly selected object (a click in the view) opens the tree down to it once; the rows can be folded after.
    for (const r of tree.rows) if (r.selected_object && objects[r.id] && revealed[r.id] !== r.selected_object) {
      revealed[r.id] = r.selected_object;
      const parent = Object.fromEntries(objects[r.id].rows.map(o => [o.id, o.parent]));
      opened.add(r.id);
      for (let id = parent[r.selected_object]; id; id = parent[id]) { opened.add(`${r.id}|${id}`); opened.delete(`${r.id}|!${id}`); }
    }
    for (const r of tree.rows) if (!r.selected_object) delete revealed[r.id];
    const chosen = tree.rows.findIndex(r => r.active);
    if (chosen >= 0 && revealed[''] !== tree.rows[chosen].id) {
      revealed[''] = tree.rows[chosen].id;
      for (let i = chosen - 1, depth = tree.rows[chosen].depth; i >= 0 && depth > 0; i--) {
        const r = tree.rows[i];
        if (r.depth >= depth) continue;
        depth = r.depth;
        const key = foldKey(r);
        key.startsWith('!') ? opened.delete(key) : opened.add(key);
      }
    }
    if (!dragged) renderTree();
  }
  function toggleOpen(key) { opened.has(key) ? opened.delete(key) : opened.add(key); saveOpened(); loadTree(true); }
  // Choosing a parent by clicking: in the tree (an entity or one of a robot's links) or in the 3D view.
  function setPicking(on) { act('ui/pick_parent', {on}); }

  $('rl-tree').addEventListener('click', event => {
    const caret = event.target.closest('.caret[data-open]');
    if (caret) { toggleOpen(caret.dataset.open); return; }
    const row = event.target.closest('.rl-row'); if (!row) return;
    if (row.dataset.more) { listed[row.dataset.more] = (listed[row.dataset.more] || PAGE) + PAGE * 5; renderTree(); return; }
    if (ui && ui.picking && ((row.dataset.id || '').startsWith('entity:') || row.dataset.joint)) {
      const target = (row.dataset.of || row.dataset.id).slice(7);
      api('ui/pick_parent', {on: false}).then(() => parentDialog({target, body: row.dataset.link || null}));
      return;
    }
    if (row.dataset.joint) { act('outliner/joint', {id: row.dataset.of, joint: row.dataset.joint}); return; }
    const button = event.target.closest('.rl-sw');
    if (row.dataset.object !== undefined) {
      const body = {id: row.dataset.entity, object: row.dataset.object};
      act(button ? 'outliner/toggle_object' : 'outliner/select_object', button ? {...body, what: 'hidden'} : body); return;
    }
    if (button) { act('outliner/toggle', {id: row.dataset.id, what: button.dataset.what}); return; }
    if (event.ctrlKey || event.metaKey) { act('outliner/select', {id: row.dataset.id, mode: 'toggle'}); return; }
    if (event.shiftKey) {
      const ids = [...$('rl-tree').querySelectorAll('.rl-row[data-id]')].map(r => r.dataset.id);
      const active = (tree.rows.find(r => r.active) || {}).id, [a, b] = [ids.indexOf(active), ids.indexOf(row.dataset.id)];
      act('outliner/select', {id: row.dataset.id, mode: 'range', ids: a < 0 ? [row.dataset.id] : ids.slice(Math.min(a, b), Math.max(a, b) + 1)});
      return;
    }
    act('outliner/select', {id: row.dataset.id});
  });
  $('rl-tree').addEventListener('dblclick', event => {
    const row = event.target.closest('.rl-row'); if (!row || event.target.closest('.rl-sw, .caret')) return;
    if (row.dataset.object !== undefined) act('outliner/select_object', {id: row.dataset.entity, object: row.dataset.object, focus: true});
    else if (row.dataset.id) act('outliner/focus', {id: row.dataset.id});
  });
  $('rl-tree').addEventListener('contextmenu', async event => {
    const row = event.target.closest('.rl-row');
    if (!row) { menu(event, emptyMenu()); return; }  // the tree's empty space
    event.preventDefault();
    if (row.dataset.object !== undefined) {
      await act('outliner/select_object', {id: row.dataset.entity, object: row.dataset.object});
      const o = (objects[row.dataset.entity]?.rows || []).find(x => x.id === row.dataset.object) || {};
      menu(event, objectMenu(o, row.dataset.entity, row.dataset.object));
      return;
    }
    if (row.dataset.link) {  // a robot's link: sensors go on it
      menu(event, [...sensorItems(row.dataset.of.slice(7), row.dataset.link)]);
      return;
    }
    if (!row.dataset.id) return;
    const r = tree.rows.find(x => x.id === row.dataset.id) || {};
    if (!r.selected) await act('outliner/select', {id: row.dataset.id});
    menu(event, entityMenu(r));
  });
  function objectMenu(o, entity, id) {
    return [['聚焦', () => act('outliner/select_object', {id: entity, object: id, focus: true}), false, '', 'F'],
      [o.hidden ? '显示' : '隐藏', () => act('ui/object', {what: 'hidden'}), false, '', 'H'],
      [o.excluded ? '恢复到场景' : '从场景中移除', () => act('ui/object', {what: 'exclude'}), false, o.excluded ? '' : 'danger'],
      ...(o.kind === 'object' && !o.excluded ? [['取出为独立物体', () => act('ui/object', {what: 'extract'})]] : [])];
  }
  // Drag a row onto another (its parent: kept in place) or onto one of a robot's links (mounted / fixed there);
  // hovering a robot opens its links. Dropped on empty space: no parent.
  let dragged = null, hoverOpen = null;
  const clearDrop = () => document.querySelectorAll('.rl-row.drop').forEach(e => e.classList.remove('drop'));
  $('rl-tree').addEventListener('dragstart', event => {
    const joint = event.target.closest('.rl-row[data-joint]');
    if (joint) {  // a joint: only somewhere that takes one (the task's subject), not onto another row
      event.dataTransfer.effectAllowed = 'link';
      event.dataTransfer.setData('text/plain', `joint:${joint.dataset.of.slice(7)}#${joint.dataset.joint}`);
      return;
    }
    const row = event.target.closest('.rl-row[data-id]'); if (row && row.dataset.id.startsWith('entity:')) {
    dragged = row.dataset.id; event.dataTransfer.effectAllowed = 'link'; event.dataTransfer.setData('text/plain', dragged); row.classList.add('dragging'); } });
  $('rl-tree').addEventListener('dragover', event => {
    if (!dragged) return; event.preventDefault();
    const row = event.target.closest('.rl-row[data-id], .rl-row[data-link]');
    if (row && row.classList.contains('drop')) return;
    clearDrop(); clearTimeout(hoverOpen && hoverOpen.timer); hoverOpen = null;
    if (!row || row.dataset.id === dragged) return;
    row.classList.add('drop');
    const r = row.dataset.id && tree.rows.find(x => x.id === row.dataset.id);
    if (r && r.joints && r.joints.length && !opened.has(`j:${r.id}`))
      hoverOpen = {timer: setTimeout(() => { opened.add(`j:${r.id}`); saveOpened(); renderTree(); }, 550)};
  });
  $('rl-tree').addEventListener('drop', event => {
    if (!dragged) return; event.preventDefault();
    const row = event.target.closest('.rl-row[data-id], .rl-row[data-link]'), source = dragged; dragged = null;
    clearDrop(); clearTimeout(hoverOpen && hoverOpen.timer);
    if (row && row.dataset.id === source) return renderTree();
    if (!row) { act('outliner/bind', {id: source, target: null}); return; }  // on empty space: no parent, kept in place
    if (row.dataset.id && !row.dataset.id.startsWith('entity:')) return renderTree();
    const target = (row.dataset.of || row.dataset.id).slice(7);
    api('outliner/select', {id: source}).then(async () => { await refreshInspector(); parentDialog({target, body: row.dataset.link || null}); });
  });
  $('rl-tree').addEventListener('dragend', () => { dragged = null; clearDrop(); clearTimeout(hoverOpen && hoverOpen.timer); renderTree(); });
  $('rl-filter').addEventListener('input', () => loadTree(true));

  // Right-click in the 3D view: select what is under the pointer (a click viser sees), then the same menu.
  let rightDown = null;
  const onCanvas = e => e.target && e.target.tagName === 'CANVAS' && !document.body.classList.contains('rl-classic');
  document.addEventListener('pointerdown', e => { if (e.button === 2 && onCanvas(e)) rightDown = {x: e.clientX, y: e.clientY}; }, true);
  document.addEventListener('contextmenu', e => { if (onCanvas(e)) e.preventDefault(); }, true);
  document.addEventListener('pointerup', async e => {
    if (e.button !== 2 || !rightDown) return;
    const at = rightDown; rightDown = null;
    if (Math.hypot(e.clientX - at.x, e.clientY - at.y) > 4) return;  // a right-drag pans the view
    const canvas = e.target, init = {bubbles: true, cancelable: true, clientX: at.x, clientY: at.y, button: 0, pointerId: 1, isPrimary: true, pointerType: 'mouse'};
    canvas.dispatchEvent(new PointerEvent('pointerdown', {...init, buttons: 1}));
    canvas.dispatchEvent(new PointerEvent('pointerup', {...init, buttons: 0}));
    canvas.dispatchEvent(new MouseEvent('click', init));
    await new Promise(resolve => setTimeout(resolve, 260));
    await loadTree(true);
    const r = tree.rows.find(x => x.active);
    const box = {left: at.x, bottom: at.y};
    if (!r) { menu(null, emptyMenu(), false, box); return; }  // nothing under the pointer
    if (r.selected_object) {
      const o = (objects[r.id]?.rows || []).find(x => x.id === r.selected_object) || {kind: 'object'};
      menu(null, objectMenu(o, r.id, r.selected_object), false, box);
    } else {
      const state = await api('ui/state');
      menu(null, entityMenu(r, state.hit && 'entity:' + state.hit.path === r.id ? state.hit.body : ''), false, box);
    }
  }, true);

  // ------------------------------------------------------------------ add drawer (the asset shelf)
  async function openDrawer() {
    const drawer = $('rl-drawer');
    if (!drawer.querySelector('iframe')) {
      const frame = document.createElement('iframe'); frame.srcdoc = await (await fetch(API + 'ui/shelf.html')).text(); frame.title = '资产架';
      drawer.appendChild(frame);
    }
    drawer.hidden = false;
  }
  $('rl-add').onclick = openDrawer;
  $('rl-drawer-close').onclick = () => { $('rl-drawer').hidden = true; };

  // ------------------------------------------------------------------ number fields (Blender-like)
  const fmt = (v, d = 3) => (typeof v === 'number' && isFinite(v) ? String(+v.toFixed(d)) : '');
  function nf(key, value, {step = .01, digits = 3, axis = '', off = false, unit = ''} = {}) {
    return `<div class="rl-nf${off ? ' off' : ''}" data-nf="${esc(key)}" data-step="${step}" data-digits="${digits}" data-value="${value ?? ''}">
      <button class="st" data-dir="-1" tabindex="-1">${I.left}</button>${axis ? `<b class="${axis}">${axis.toUpperCase()}</b>` : ''}
      <input value="${fmt(value, digits)}" tabindex="-1">${unit ? `<i class="u">${esc(unit)}</i>` : ''}<button class="st" data-dir="1" tabindex="-1">${I.right}</button></div>`;
  }
  let interacting = false;
  // What a field changes: `final` commits (one undo step), otherwise it previews while dragging.
  function commitField(key, value, final) {
    const d = inspector, [kind, a, b] = key.split(':');
    if (kind === 'pos' || kind === 'rot') {
      const which = kind === 'pos' ? 'position' : 'rotation', vector = [...d[which]]; vector[+a] = value; d[which] = vector;
      return final ? finish('ui/pose', {[which]: vector}) : sendLive('ui/pose', {[which]: vector});
    }
    if (kind === 'scale') { const vector = [...d.scale]; vector[+a] = value; d.scale = vector;
      return final ? finish('ui/scale', {value: vector}) : sendLive('ui/scale', {value: vector}); }
    if (kind === 'size') { const size = [...d.shape.size]; size[+a] = value; d.shape.size = size;
      return final ? finish('ui/shape', {shape: d.shape.shape, size}) : sendLive('ui/shape', {shape: d.shape.shape, size}); }
    if (kind === 'joint') return final ? finish('ui/initial', {joint: a, value, commit: true}) : sendLive('ui/initial', {joint: a, value});
    if (kind === 'smooth') {  // the curves' smoothing: redraws them, nothing is written
      smoothing = Math.min(0.99, Math.max(0, Math.round(value * 100) / 100));
      if (store) store.setItem('rl.smoothing', smoothing);
      return drawCharts();
    }
    if (!final) return;
    if (kind === 'period') return act('outliner/component', {role: a, field: kind, value});
    if (kind === 'hist') return act('outliner/history', {role: a, key: key.split(':').slice(2).join(':'), frames: Math.max(1, Math.round(value))});
    if (kind === 'preset') {  // a generated policy's own parameter: write policy.py again
      const preset = ((d.scene || {}).network || {}).preset || {};
      if (!preset.name) return;
      return act('outliner/policy_preset', {name: preset.name, parameters: {[a]: value}});
    }
    if (kind === 'taskp') return editTask({index: +a, parameters: {[b]: value}});  // a condition's threshold
    if (kind === 'taskt') return editTask({op: 'task', parameters: {[a]: value}});  // the task's own value
    if (kind === 'rw') return editTask(['alive', 'success', 'failure'].includes(a) ? {op: 'reward', [a]: value}
      : {op: 'reward', index: +a, weight: value});
    if (kind === 'rwa') return editTask({op: 'reward', index: +a, arg: b, value});  // a reward term's number
    if (kind === 'rwh') return editTask({op: 'reward', index: +a, half: value});  // a gain's halving distance
    if (kind === 'train') return editTraining({op: 'set', name: a, value});  // a training-page field
    if (kind === 'rand') {  // a range of a domain-randomization row: <row>:<argument>:<low|high>
      const [index, arg, which] = key.split(':').slice(1), row = ((training || {}).randomization || [])[+index];
      if (!row) return;
      const range = [...row.args[arg]];
      range[+which] = value;
      return editTraining({op: 'arg', index: +index, arg, value: range});
    }
    if (kind === 'randn') {  // a single number of a domain-randomization row
      const [index, arg] = key.split(':').slice(1), row = ((training || {}).randomization || [])[+index];
      if (!row) return;
      return editTraining({op: 'number', index: +index, arg, value: [value]});
    }
    if (kind === 'mass') return value > 0 ? act('ui/parameter', {name: 'mass', value}) : renderInspector();
    if (kind === 'param') {
      const field = (d.parameters || []).find(f => f.name === a);
      if (field && field.type === 'vector') { const v = [...field.value]; v[+b] = value; field.value = v; return act('ui/parameter', {name: a, value: v}); }
      return act('ui/parameter', {name: a, value: field && field.type === 'integer' ? Math.round(value) : value});
    }
    if (kind === 'pdict') {
      const [, name, entry, i] = key.split(':'), field = (d.parameters || []).find(f => f.name === name);
      const table = JSON.parse(JSON.stringify(field.value));
      if (Array.isArray(table[entry])) table[entry][+i] = value; else table[entry] = value;
      field.value = table;
      return act('ui/parameter', {name, value: table});
    }
    if (kind === 'yaw') { const r = d.reset, yaw = [...r.yaw]; yaw[+a] = value * Math.PI / 180;
      return act('ui/reset', {region: r.region, yaw, interval: r.interval}); }
    if (kind === 'interval') return act('ui/reset', {region: d.reset.region, yaw: d.reset.yaw, interval: value || null});
    if (kind === 'speed' || kind === 'turn') { const m = {...d.motion.draft};
      if (kind === 'turn') m.turn = value;
      else { const s = Array.isArray(m.speed) ? [...m.speed] : [m.speed ?? .1, m.speed ?? .1]; s[+a] = value; m.speed = s[0] === s[1] ? s[0] : s; }
      return act('ui/motion', {motion: m}); }
  }
  function fieldValue(el) { return parseFloat(el.dataset.value); }
  function showField(el, value) { el.dataset.value = value; el.querySelector('input').value = fmt(value, +el.dataset.digits); }
  document.addEventListener('mousedown', event => {
    const field = event.target.closest('#rl-app .rl-nf'); if (!field || field.classList.contains('edit')) return;
    event.preventDefault();
    const step = +field.dataset.step, stepper = event.target.closest('.st');
    if (stepper) { const value = (fieldValue(field) || 0) + step * +stepper.dataset.dir; showField(field, value); commitField(field.dataset.nf, value, true); return; }
    const start = event.clientX, base = fieldValue(field) || 0;
    let moved = false; interacting = true;
    const move = e => {
      if (!moved && Math.abs(e.clientX - start) < 3) return;
      moved = true; document.body.style.cursor = 'ew-resize';
      const value = base + Math.round((e.clientX - start) / 3) * step * (e.shiftKey ? .1 : 1);
      showField(field, value); commitField(field.dataset.nf, value, false);
    };
    const up = () => {
      removeEventListener('mousemove', move); removeEventListener('mouseup', up); document.body.style.cursor = '';
      if (moved) { interacting = false; commitField(field.dataset.nf, fieldValue(field), true); return; }
      field.classList.add('edit'); const input = field.querySelector('input'); input.focus(); input.select();
    };
    addEventListener('mousemove', move); addEventListener('mouseup', up);
  }, true);
  function endEdit(input, keep) {
    const field = input.closest('.rl-nf'); if (!field || !field.classList.contains('edit')) return;
    field.classList.remove('edit'); interacting = false;
    const value = parseFloat(input.value);
    if (keep && isFinite(value) && value !== fieldValue(field)) { showField(field, value); commitField(field.dataset.nf, value, true); }
    else showField(field, fieldValue(field));
  }
  document.addEventListener('keydown', e => { const input = e.target.closest?.('.rl-nf input'); if (!input) return;
    if (e.key === 'Enter') { e.preventDefault(); endEdit(input, true); input.blur(); }
    if (e.key === 'Escape') { e.preventDefault(); endEdit(input, false); input.blur(); } }, true);
  document.addEventListener('focusout', e => { if (e.target.closest?.('.rl-nf input')) endEdit(e.target, true); }, true);

  // ------------------------------------------------------------------ properties of the selection (or of the scene)
  let inspector = {revision: null};
  async function refreshInspector() {  // the selection as it is now (before a dialog reads it)
    const data = await api('ui/inspector');
    if (data.owner !== undefined) { inspector = data; renderInspector(); }
  }
  const SECTIONS = ['task', 'policy', 'robots', 'transform', 'view', 'params', 'observe', 'control', 'shape', 'reset', 'motion', 'advanced'];
  const order = JSON.parse((store && store.getItem('rl.order')) || '[]');
  const folded = new Set(JSON.parse((store && store.getItem('rl.folded')) || '["advanced"]'));
  const saveSections = () => { if (store) { store.setItem('rl.order', JSON.stringify(order)); store.setItem('rl.folded', JSON.stringify([...folded])); } };
  const vec3 = (label, kind, values, opts) => `<div class="rl-row3"><span>${label}</span>${values.map((v, i) => nf(`${kind}:${i}`, v, {...opts, axis: 'xyz'[i]})).join('')}</div>`;

  // The task: one or more conditions (each a subject -- an entity or a joint -- and the state it should reach), which
  // must all hold together for the hold time. A condition may read one more entity (a point, a region, a direction).
  function conditionCard(c, many) {
    const subject = c.subject || {};
    const remove = many ? `<button class="rl-icon sm" data-task-remove="${c.index}" title="去掉这个条件">${I.x}</button>` : '';
    let rows = `<div class="rl-field rl-subject" data-subject-drop="${c.index}"><span class="rl-lbl">主体</span>
      <button class="rl-pick${subject.value ? '' : ' empty'}" data-subject="${c.index}" title="也可以从左边列表拖实体或关节到这里">
      <span>${esc(subject.label || '选择…')}</span>${I.chev}</button>${remove}</div>
      <div class="rl-field"><span class="rl-lbl">状态</span>${dd(c.states || [], c.name,
      value => editTask({index: c.index, name: value}), {placeholder: '选择…', disabled: !subject.value})}</div>`;
    for (const slot of c.slots || []) {
      const choices = (slot.options || []).map(item => [item[0], item[1], item[1]]);
      const open = slot.path ? `<button class="rl-icon sm" data-path="${esc(slot.path)}" title="选中它">${I.open}</button>` : '';
      const add = slot.create ? `<button class="rl-icon sm" data-task-new="${c.index}:${esc(slot.name)}" title="新建一个${esc(slot.label)}">${I.plus}</button>` : '';
      rows += `<div class="rl-field"><span class="rl-lbl">${esc(slot.label)}</span>
        ${dd(choices, slot.value, value => editTask({index: c.index, slots: {[slot.name]: value}}),
        {placeholder: choices.length ? '选择…' : `还没有${slot.label}`, disabled: !choices.length})}${open}${add}</div>`;
    }
    for (const f of c.parameters || [])
      rows += `<div class="rl-field"><span class="rl-lbl">${esc(f.label)}</span>${nf(`taskp:${c.index}:${f.name}`, f.value,
        {step: f.unit === 'm' ? .01 : .05, digits: 3, unit: f.unit || ''})}</div>`;
    return `<div class="rl-comp rl-task${c.ready ? ' live' : ''}" data-condition="${c.index}">${rows}</div>`;
  }
  // The one look of a way into the code: a small 代码 link, opening the file (at symbol's class or def if given).
  // label '' gives the icon alone (a dense row); the tooltip always says which file and definition it opens.
  const codeLink = (file, symbol, label = '代码') => `<button class="rl-codelink${label ? '' : ' icon'}" data-code="${esc(file)}"${symbol
    ? ` data-symbol="${esc(symbol)}"` : ''} title="在代码面板打开 ${esc(file)}${symbol ? ` 的 ${esc(symbol)}` : ''}">${I.code}${label ? `<span>${label}</span>` : ''}</button>`;
  function taskCard(s) {
    const k = s.task || {}, conditions = k.conditions || [], many = conditions.length > 1;
    if (k.state === 'readonly' && !k.conditions) {  // task.py is not Task = compose(...): what it reads, read-only
      const m = k.summary || {}, row = (label, items) => items && items.length
        ? `<div class="rl-field"><span class="rl-lbl">${label}</span><span class="rl-ro" title="${esc(items.join(' · '))}">${items.map(esc).join(' · ')}</span></div>` : '';
      return `<div class="rl-comp rl-task"><div class="top"><strong>task.py</strong></div>
        ${row('读取', m.reads)}${row('用到', m.uses)}<div class="rl-why" title="${esc(k.reason || '')}">${esc(k.reason || '')}</div>
        <button class="rl-btn wide subtle" data-task-replace>${I.plus}<span>用任务卡重写…</span></button></div>`;
    }
    const add = `<button class="rl-btn wide subtle above" data-task-add>${I.plus}<span>添加条件</span></button>`;
    // 达成: true together for the time (leaving restarts the count); 全程: true from the start (leaving fails).
    const tips = {reach: '条件同时成立满这个时长算成功；中途不成立就重新计时', keep: '条件从开始就要一直成立；一旦不成立算失败，成立满这个时长算成功'};
    // 方式 and how long on one row: 达成 / 全程 then the seconds.
    const shown = (k.parameters || []).filter(f => !f.internal), hold = shown.find(f => f.name === 'hold');
    let whole = `<div class="rl-field rl-modeline"><span class="rl-lbl">方式</span><div class="rl-seg">${(k.modes || []).map(([key, label]) =>
      `<button data-task-mode="${key}" class="${k.mode === key ? 'on' : ''}" title="${esc(tips[key] || '')}">${esc(label)}</button>`).join('')}</div>
      ${hold ? nf('taskt:hold', hold.value, {step: .1, digits: 2, unit: hold.unit || ''}) : ''}</div>`;
    whole += shown.filter(f => f !== hold).map(f => `<div class="rl-field"><span class="rl-lbl">${esc(f.label)}</span>
      ${nf(`taskt:${f.name}`, f.value, {step: .1, digits: 2, unit: f.unit || ''})}</div>`).join('');
    // Between two conditions a bridge floats on the line joining them: how the one joins the next. A click switches
    // 且 / 或 (然后, a sequence, is supported by task.py but not offered here yet).
    const links = k.links || [], names = {and: '且', or: '或', then: '然后'};
    const bridge = i => `<div class="rl-bridge"><button class="rl-bridge-pill" data-tlink="${i}:${links[i] === 'or' ? 'and' : 'or'}"
      title="点击切换 且 / 或">${names[links[i]] || '且'}</button></div>`;
    return add + conditions.map((c, i) => conditionCard(c, many) + (i < conditions.length - 1 ? bridge(i) : '')).join('')
      + `<div class="rl-comp rl-task">${whole}</div>` + rewardCard(k.reward);
  }
  // What the task pays, below it (as the policy's arrow leads to what it drives). Every row is added, with its own
  // sign: 每秒 存活 and each term (weight × what it measures, or weight × closeness -- full at zero, halving every
  // ``half``, shared/tasks.py Closeness); 一次 success and failure. Any row can be removed and added back. Each term
  // says what it measures in the scene now and what that gives; hovering it draws the measurement (ui/reward_show).
  const UNIT_SAID = {m: '米', rad: '弧度', s: '秒', 'm/s': 'm/s', 'rad/s': 'rad/s', 'N·m': 'N·m', '': '单位'};
  const signed = v => Math.abs(v) < 5e-3 ? '0' : (v > 0 ? '+' : '−') + (Math.abs(v) >= 10 ? Math.abs(v).toFixed(0) : String(+Math.abs(v).toPrecision(2)));
  function rewardCard(r) {
    if (!r) return '';
    const arrow = `<div class="rl-flow" style="--c:var(--mod)"><svg viewBox="0 0 12 30" width="12" height="30"><path d="M6 2v24"
      stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M1.5 21.5 6 27l4.5-5.5" fill="none" stroke="currentColor"
      stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>`;
    const preview = r.preview || [], offered = r.offered || [], specs = r.specs || {};
    const x = (key, tip = '去掉') => `<button class="rl-icon sm" data-reward-remove="${key}" title="${tip}">${I.x}</button>`;
    const say = (text, field, tail = '分', tip = '') => `<div class="rl-rline"${tip ? ` title="${esc(tip)}"` : ''}><span class="say">${text}</span>${field}<span class="say">${tail}</span></div>`;
    const basic = (key, label, say_, field, tip) => `<div class="rl-rterm"><div class="hd"><b${tip ? ` title="${esc(tip)}"` : ''}>${label}</b><span class="grow"></span>${x(key)}</div>${say(say_, field)}</div>`;
    const alive = r.alive || 0, success = r.success && r.success.value, failure = r.failure && r.failure.value;
    let total = alive;
    // The same measure more than once (a distance closing in from far and another only near): each named by its scale.
    const same = term => term.kind + JSON.stringify(term.args);
    const twice = new Set((r.terms || []).map(same).filter((key, i, all) => all.indexOf(key) !== i));
    const terms = (r.terms || []).map((term, i) => {
      const spec = specs[term.kind] || {}, unit = spec.unit ?? '', per = UNIT_SAID[unit] || unit, now = preview[i] || {};
      const args = (r.kinds[term.kind] || []).filter(a => a.kind !== 'number').map(a =>
        dd(r.choices[a.kind] || [], term.args[a.name], value => editTask({op: 'reward', index: i, arg: a.name, value}),
           {placeholder: a.label})).join(['distance', 'approach'].includes(term.kind) ? '<span class="to">→</span>' : '');
      // a number argument (a joint's target angle, how long a foot must be in the air) on its own line, with its unit
      const numbers = (r.kinds[term.kind] || []).filter(a => a.kind === 'number').map(a =>
        say(a.label, nf(`rwa:${i}:${a.name}`, +term.args[a.name], {step: .05, digits: 3}), per)).join('');
      // small weights (a torque's 1e-5) keep their digits instead of reading 0
      const w = Math.abs(term.weight), digits = w && w < 1e-3 ? Math.ceil(-Math.log10(w)) + 2 : 4;
      const close = term.half != null, weight = nf(`rw:${i}`, term.weight, {step: w >= 1 ? 1 : w && w < .01 ? w : .01, digits});
      if (now.live) total += now.rate;
      const zero = {outside: '在区域内', distance: '已到达', angle: '已对齐'}[term.kind];
      const amount = !now.live ? '' : now.value === 0 && zero ? zero
        : unit === 'rad' ? `${(now.value * 180 / Math.PI).toFixed(0)}°` : `${+now.value.toPrecision(2)} ${per}`;
      const now_ = now.live ? `<span>开局 ${esc(amount)}</span><b>${signed(now.rate)} 分</b>` : '<span>训练时才有值</span>';
      const shape = spec.half == null ? '' : `<div class="rl-seg">${[['amount', '按量', '分数 = 系数 × 量'],
        ['closeness', '贴近', '量为 0 时得满系数，每多“减半”这么多只剩一半']].map(([key, label, tip]) =>
        `<button data-reward-shape="${i}:${key}" class="${(key === 'closeness') === close ? 'on' : ''}" title="${tip}">${label}</button>`).join('')}</div>`;
      const rule = close
        ? say('为 0 时', weight) + say(`每${unit === 'rad' ? '偏' : '远'}`, nf(`rwh:${i}`, term.half, {step: unit === 'rad' ? .05 : .02, digits: 3}), `${per}减半`)
        : say(`每${unit ? ' 1 ' + esc(per) : ''}`, weight, '分', '正数加分，负数扣分');
      return `<div class="rl-rterm${now.live ? ' live' : ''}" data-reward-term="${i}">
        <div class="hd"><b>${esc(spec.label || term.label.split(' ')[0])}</b>${twice.has(same(term)) && close
          ? `<span class="rl-rsub">${unit === 'rad' ? `${+(term.half * 180 / Math.PI).toFixed(0)}° 内` : `${+term.half.toPrecision(3)} ${esc(per)}内`}</span>` : ''}
          <span class="grow"></span>${shape}${x(i)}</div>
        ${args ? `<div class="args">${args}</div>` : ''}${numbers}${rule}
        <div class="rl-rnow">${now_}</div></div>`;
    }).join('');
    // 存活 / 成功 / 失败 removed pay 0 and wait in the add menu, with the catalog's terms.
    const missing = [!alive && ['alive', '存活', '', '基本'], r.success && !success && ['success', '成功', '', '基本'],
      r.failure && !failure && ['failure', '失败', '', '基本']].filter(Boolean);
    const menu = [...missing, ...(r.categories || []).flatMap(c => offered.filter(o => o.category === c).map(o => [o.kind, o.label, '', c]))];
    const add = menu.length ? `<div class="rl-iadd">${dd(menu, null, kind => editTask({op: 'reward', add: kind}), {placeholder: '添加奖励项…', search: false})}</div>` : '';
    const once = [success ? basic('success', '成功', '达成时', nf('rw:success', success, {step: 10, digits: 1})) : '',
      failure ? basic('failure', '失败', '失败时', nf('rw:failure', failure, {step: 1, digits: 2}), r.failure.reasons.join('、')) : ''].join('');
    const aliveTip = '每秒都给的分。只有负分项时，提前失败结束反而少扣，策略会学着“早死”；正的存活分抵消这一点';
    return arrow + `<div class="rl-comp rl-task rl-reward"><div class="top"><strong>奖励</strong><span class="grow"></span>
        <span class="rl-total" title="开局时每秒的合计">开局每秒 ${signed(total)} 分</span></div>
      <div class="rl-rgroup"><h5>每秒</h5>${alive ? basic('alive', '存活', '每秒', nf('rw:alive', alive, {step: 1, digits: 1}), aliveTip) : ''}${terms}</div>
      ${once ? `<div class="rl-rgroup"><h5>一次</h5>${once}</div>` : ''}${add}</div>`;
  }
  // Hovering a term draws what it measures in the 3D view; leaving takes it away.
  let rewardShown = null;
  const showReward = index => { if (index === rewardShown) return; rewardShown = index; api('ui/reward_show', {index}).catch(() => {}); };
  $('rl-right').addEventListener('mouseover', event => {
    const row = event.target.closest('[data-reward-term]');
    if (row && row.classList.contains('live')) showReward(+row.dataset.rewardTerm);
  });
  $('rl-right').addEventListener('mouseout', event => {
    const row = event.target.closest('[data-reward-term]');
    if (row && !row.contains(event.relatedTarget)) showReward(null);
  });
  // A condition the same way: who takes part, what it asks and whether it holds in the scene now.
  let conditionShown = null;
  const showCondition = index => { if (index === conditionShown) return; conditionShown = index; api('ui/condition_show', {index}).catch(() => {}); };
  $('rl-right').addEventListener('mouseover', event => {
    const card = event.target.closest('[data-condition]');
    if (card && card.classList.contains('live')) showCondition(+card.dataset.condition);
  });
  $('rl-right').addEventListener('mouseout', event => {
    const card = event.target.closest('[data-condition]');
    if (card && !card.contains(event.relatedTarget)) showCondition(null);
  });
  // ------------------------------------------------------------------ the 训练 page (train.yaml)
  // The top bar switches between the scene (3D view and its panels) and the training page: the recipe's steps and
  // rates, and the domain-randomization table. Both write train.yaml on 保存; later the running training tasks and
  // their curves go on this page.
  let mainTab = (store && store.getItem('rl.main')) || 'scene';
  let training = null;  // ui/training: {revision, fields, randomization, entities, kinds, categories, dirty}
  function setMain(tab) {
    if (tab === 'home') {  // the home page sits over either tab; it is not kept as the tab to reopen
      return showHome(true);
    }
    if (!$('rl-home').hidden) showHome(false);
    mainTab = tab;
    if (store) store.setItem('rl.main', tab);
    $('rl-app').dataset.main = tab;
    $('rl-train').hidden = tab !== 'train';
    if (tab === 'train') loadTraining();
    if (typeof renderSteps === 'function') renderSteps();
  }
  async function loadTraining(force) {
    try {
      const data = await api('ui/training' + (!force && training && training.revision != null ? `?revision=${training.revision}` : ''));
      if (data.fields) { training = data; renderTraining(); } else if (training) training.revision = data.revision;
    } catch (error) { /* a project without a readable train.yaml */ }
  }
  function editTraining(body) {
    return act('outliner/training', body).then(data => { if (data && data.fields) { training = data; renderTraining(); } return data; });
  }
  function settingsHtml() {
    if (training.error) return `<section class="rl-tcard"><div class="rl-rnote">${esc(training.error)}</div></section>`;
    const values = training.fields, find = name => values.find(field => field.name === name);
    // A field: its label above its number; a section is one row of fields, all sections in one card so the columns line up.
    const field = name => {
      const f = find(name);
      if (!f) return '';
      if (f.boolean) return `<div class="rl-tcell"><span>${esc(f.label)}</span>
        <div class="rl-tbool"><span class="rl-toggle${f.value ? ' on' : ''}" data-train-bool="${esc(f.name)}"></span></div></div>`;
      return `<div class="rl-tcell"><span>${esc(f.label)}</span>
        ${f.value === null ? `<input data-train-json="${esc(f.name)}" placeholder="未设置">`
          : nf(`train:${f.name}`, f.value, {step: f.step, digits: f.integer ? 0 : f.step < 1e-3 ? 6 : 4})}</div>`;
    };
    const section = (title, names) => `<div class="rl-tsec"><h5>${title}</h5><div class="rl-tcells">${names.map(field).join('')}</div></div>`;
    const kinds = training.kinds || {};
    const fits = (kind, entity) => kind.category !== '机器人' || entity.robot;
    const entityOptions = (kind, row) => (training.entities || []).filter(e => fits(kinds[kind], e))
      .map(e => [e.key, e.label]);
    let rows = (training.randomization || []).map((row, index) => {
      if (!kinds[row.kind])  // a property the fields do not cover (a per-body mass, a com): shown, edited in train.yaml
        return `<div class="rl-rrow raw"><span class="rl-rkind">${esc(row.label || row.kind)}</span>
          <span class="rl-rent">${esc(row.entity)}</span><span class="rl-rnote">${esc(row.note || '')}</span><span></span></div>`;
      const args = kinds[row.kind].args.map(arg => {
        if (arg.kind === 'choice')
          return dd(arg.choices, row.args[arg.name], value => editTraining({op: 'choice', index, arg: arg.name, value}), {scope: 'rg'});
        const step = arg.step || .01, digits = arg.integer ? 0 : 3;
        if (arg.kind === 'range')
          return `<span class="rl-rrange" title="${esc(arg.label)}">${nf(`rand:${index}:${arg.name}:0`, row.args[arg.name][0], {step, digits})}
            <i>–</i>${nf(`rand:${index}:${arg.name}:1`, row.args[arg.name][1], {step, digits})}${arg.unit ? `<em>${esc(arg.unit)}</em>` : ''}</span>`;
        return `<span class="rl-rrange" title="${esc(arg.label)}">${nf(`randn:${index}:${arg.name}`, row.args[arg.name], {step, digits})}${arg.unit ? `<em>${esc(arg.unit)}</em>` : ''}</span>`;
      }).join('');
      return `<div class="rl-rrow"><span class="rl-rkind">${esc(kinds[row.kind].label)}</span>
        ${dd(entityOptions(row.kind, row), row.entity, value => editTraining({op: 'entity', index, entity: value}), {placeholder: '实体', scope: 'rg'})}
        <div class="rl-rargs">${args}</div>
        <button class="rl-icon sm" data-rand-remove="${index}" title="去掉">${I.x}</button></div>`;
    }).join('');
    const menu = (training.categories || []).flatMap(category => Object.entries(kinds)
      .filter(([, kind]) => kind.category === category).map(([kind, spec]) => [kind, spec.label, '', category]));
    if (!(training.entities || []).length) rows = `<div class="rl-rnote">场景里没有可以随机化的物体或机器人</div>` + rows;
    else rows += `<div class="rl-iadd">${dd(menu, null, kind => editTraining({op: 'add', kind}), {placeholder: '添加随机化项…', search: false, scope: 'rg'})}</div>`;
    // 档位: a starting point for the run's length and cost; it fills the numbers below (保存 writes them), and the
    // numbers themselves are what train.yaml holds -- change one and the tier reads 自定义.
    const tiers = training.tiers || [], tier = tiers.find(item => item.name === training.tier) || {};
    const tierSeg = `<div class="rl-seg">${tiers.filter(item => item.name !== 'custom').map(item =>
        `<button data-tier="${esc(item.name)}" class="${training.tier === item.name ? 'on' : ''}" title="${esc(item.hint || '')}">${esc(item.label)}</button>`).join('')}</div>`;
    return `<section class="rl-tcard rl-tparams"><h4>参数${tierSeg}
        ${training.tier === 'custom' ? '<span class="rl-tiercustom">自定义</span>' : `<span class="rl-psub">${esc(tier.hint || '')}</span>`}</h4>
        ${section('环境', ['total_num_envs', 'max_steps_per_rollout_epoch', 'max_episode_steps'])}
        ${section('训练', ['max_epochs', 'update_epoch', 'save_interval', 'keep_last_checkpoints', 'keep_old_weights'])}
        ${section('学习', ['lr', 'value_lr', 'action_std'])}</section>
      ${hardwareHtml()}
      <section class="rl-tcard rl-rand"><h4>域随机化</h4>${rows}</section>`;
  }
  // 仿真与硬件: the physics engine and renderer the run (and the scene's preview) uses, and the GPUs it runs on -- of
  // this machine, or of the server chosen in 运行在 once it was checked. All go to train.yaml on 保存.
  const gb = mb => (mb / 1024).toFixed(1);
  // The memory a run of this recipe takes (from what this project's runs took at most), against what is free on the
  // chosen GPUs, and what else holds their memory now.
  function memoryShort(hw, live) {
    const free = Math.min(...hw.gpus.map(index => (live.find(item => item.index === index) || {}).free_mb).filter(v => v != null));
    return hw.need && isFinite(free) && hw.per_gpu_mb > free * .92 ? {free, need: hw.per_gpu_mb} : null;
  }
  function memoryHtml(hw, live) {
    if (!live.length) return '';
    const need = hw.need, short = memoryShort(hw, live);
    const basis = need ? `按 ${whenOf(need.from.created)} 的运行实测：${need.from.envs} 个环境峰值 ${gb(need.from.peak_mb)} GB${need.fitted ? '' : '（其中约 85% 是固定开销）'}` : '';
    const head = need
      ? `<div class="rl-mem${short ? ' short' : ''}"><b>这次约 ${gb(hw.per_gpu_mb)} GB${hw.gpus.length > 1 ? ' / 卡' : ''}</b>
          <span title="${esc(basis)}">${hw.envs} 个环境 · 固定约 ${gb(need.base_mb)} GB，每 100 个环境约 ${(need.per_env_mb * 100 / 1024).toFixed(2)} GB</span></div>`
      : '<div class="rl-mem"><span>第一次训练后，按实测显示这个项目要用多少显存</span></div>';
    const advice = !short ? '' : hw.fit
      ? `<div class="rl-memtip">空闲 ${gb(short.free)} GB 不够。<button class="rl-btn" data-fit-envs="${hw.fit}">改为 ${hw.fit} 个环境</button>，或关掉下面占用显卡的程序</div>`
      : `<div class="rl-memtip">空闲 ${gb(short.free)} GB 不够；固定开销就要约 ${gb(need.base_mb)} GB，减少环境数省不下来：先关掉下面占用显卡的程序</div>`;
    const apps = live.filter(gpu => hw.gpus.includes(gpu.index)).flatMap(gpu => {
      const listed = gpu.apps.reduce((sum, app) => sum + app.mb, 0), rest = gpu.used_mb - listed;
      return [...gpu.apps.map(app => `<span title="进程 ${app.pid}">${esc(app.job ? `训练 ${app.job}` : app.name)} ${gb(app.mb)}</span>`),
              ...(rest > 256 ? [`<span title="不属于任何计算进程：桌面显示、驱动">显示等 ${gb(rest)}</span>`] : [])];
    });
    return head + advice + (apps.length ? `<div class="rl-memapps">正在占用（GB）：${apps.join('')}</div>` : '');
  }
  function hardwareHtml() {
    const sim = training.simulation || {}, hw = training.hardware || {gpus: []};
    const seg = name => sim[name] ? `<div class="rl-seg">${sim[name].options.map(([key, label, hint]) =>
      `<button data-sim="${name}:${esc(key)}" class="${key === sim[name].value ? 'on' : ''}" title="${esc(label)}：${esc(hint || '')}">${esc(label.replace(/（.*）/, ''))}</button>`).join('')}</div>` : '';
    const remote = runAt && serverCheck && serverCheck.name === runAt && serverCheck.gpus;
    let gpus = remote ? serverCheck.gpus.map((text, index) => {
      const [name, memory] = String(text).split(',');
      return {index, name: name.replace(/NVIDIA |GeForce /g, '').trim(), memory: memory ? `${Math.round(parseInt(memory) / 1024)} GB` : ''};
    }) : runAt ? [] : (hw.available || []);
    if (!gpus.length) gpus = hw.gpus.map(index => ({index, name: '', memory: ''}));
    const live = runAt ? [] : (hw.status || []), liveOf = index => live.find(item => item.index === index);
    const cards = hw.custom ? `<span class="rl-rnote">${esc(hw.custom)}：各组件分开放置，在 train.yaml 里修改</span>`
      : gpus.map(g => { const now = liveOf(g.index);
          const said = now ? `空闲 ${gb(now.free_mb)} / ${gb(now.total_mb)} GB` : [g.name, g.memory].filter(Boolean).join(' · ');
          return `<button class="rl-gpu${hw.gpus.includes(g.index) ? ' on' : ''}" data-gpu="${g.index}" title="${esc(g.name || '')}">
          <b>GPU ${g.index}${now ? ` <small>${esc(now.name)}</small>` : ''}</b><span>${esc(said || (runAt ? '检查服务器后显示型号' : ''))}</span>
          ${now ? `<i class="rl-gbar"><i style="width:${(100 * now.used_mb / now.total_mb).toFixed(1)}%"></i></i>` : ''}</button>`; }).join('');
    const row = (title, body) => body ? `<div class="rl-tsec flat"><h5>${title}</h5><div>${body}</div></div>` : '';
    return `<section class="rl-tcard rl-hw"><h4>仿真与硬件</h4>${row('物理', seg('physics'))}${row('渲染', seg('renderer'))}
      ${row('显卡', `<div class="rl-gpus">${cards}</div>`)}${runAt || hw.custom ? '' : row('显存', memoryHtml(hw, live))}</section>`;
  }
  // ------------------------------------------------------------------ training runs (tools/training_jobs.py)
  // The page: a rail on the left (the settings, then this project's runs, newest first) and what is chosen on the
  // right. 开始训练 in the header saves, checks, trains, evaluates and records in the background (the run keeps going
  // when the editor closes); a run shows its phases, progress, curves, result and video, and its log.
  let jobs = null, jobView = (store && store.getItem('rl.jobView')) || 'settings', jobDetail = null;
  let curveGroup = (store && store.getItem('rl.curveGroup')) || 'overview';
  // Where 开始训练 runs: '' this machine, else a registered server's name (tools/servers.py).
  let runAt = (store && store.getItem('rl.runAt')) || '', serverCheck = null;
  let smoothing = +((store && store.getItem('rl.smoothing')) || 0.6);
  // What the open run's page looks at: the checkpoint chosen (null: the last) and the curves' step range (null: all).
  let jobLook = {id: null, step: null, zoom: null, wide: new Set()};
  let logOpen = !!(store && store.getItem('rl.logOpen') === '1');
  let smoothStart = smoothing;  // the field's value when a run's page is drawn: it keeps its own afterwards, so the card is not redrawn
  const JOB_STATUS = {queued: '排队中', running: '进行中', stopping: '停止中', done: '完成', failed: '失败', stopped: '已停止'};
  const PHASE_STATUS = {pending: '未开始', running: '进行中', done: '完成', failed: '失败', skipped: '跳过', stopped: '已停止'};
  const isLive = status => ['queued', 'running', 'stopping'].includes(status);
  const testingOf = job => Object.values(job.tests || {}).find(test => ['running', 'stopping'].includes(test.status));
  const busyJob = job => isLive(job.status) || !!testingOf(job);
  const clockOf = seconds => { seconds = Math.max(0, Math.round(seconds || 0));
    const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60), s = seconds % 60;
    return h ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : `${m}:${String(s).padStart(2, '0')}`; };
  const whenOf = time => { const d = new Date(time * 1000);
    return `${d.getMonth() + 1}-${String(d.getDate()).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`; };
  const durationOf = job => job.started ? clockOf((job.ended || Date.now() / 1000) - job.started) : '';
  function showJob(view) {
    jobView = view; if (store) store.setItem('rl.jobView', view);
    jobDetail = null; serverCheck = null; renderTraining(); loadJob(true);
  }
  async function loadJobs() {
    try { jobs = await api('jobs/list'); } catch (error) { jobs = {jobs: [], project: null}; }
    const known = jobView === 'settings' || jobView === 'server:' || jobs.jobs.some(job => job.id === jobView)
      || (jobs.servers || []).some(item => jobView === 'server:' + item.name);
    if (!known) jobView = 'settings';
    if (runAt && !(jobs.servers || []).some(item => item.name === runAt)) runAt = '';
  }
  async function loadJob(force) {
    if (jobView === 'settings' || jobView.startsWith('server:')) return;
    const now = Date.now();
    if (!force && jobDetail && jobDetail.id === jobView && (!busyJob(jobDetail) || now - (loadJob.at || 0) < 2500)) return;
    loadJob.at = now;
    try {
      jobDetail = await api(`jobs/detail?id=${encodeURIComponent(jobView)}&group=${encodeURIComponent(curveGroup)}`);
      renderTraining();
    } catch (error) { /* gone */ }
  }
  async function startTraining(checked) {
    // Not enough free GPU memory for what this project's runs took: say so first (fewer environments, or as it is).
    if (!checked && !runAt) await loadTraining(true);  // the GPUs as they are now
    const hw = training && training.hardware, short = !checked && !runAt && hw && memoryShort(hw, hw.status || []);
    if (short) {
      const fit = hw.fit;
      return dialog('显存可能不够', `<p>这次约需 ${gb(short.need)} GB，所选显卡空闲 ${gb(short.free)} GB。显存不够时训练会在启动时失败。</p>
        <p>${fit ? `改为 ${fit} 个环境就放得下；` : '固定开销就超出了，减少环境数省不下来；'}也可以先关掉占用显卡的程序（训练设置里列出了它们）。</p>`, [
        ['取消', '', closeDialog],
        ...(fit ? [[`改为 ${fit} 个环境并开始`, 'primary', async () => { closeDialog();
          await editTraining({op: 'set', name: 'total_num_envs', value: fit}); startTraining(true); }]] : []),
        ['仍然开始', fit ? '' : 'primary', () => { closeDialog(); startTraining(true); }]]);
    }
    const settled = await settleUnsaved('开始训练', '训练上次保存的版本，修改留在编辑器里');
    if (!settled) return;
    const job = await act('jobs/start', {server: runAt || null, saved_only: settled === 'discard'});
    if (job && job.id) { await loadJobs(); showJob(job.id); }
  }
  async function testStep(step) {
    const job = await act('jobs/test', {id: jobView, step});
    if (job && job.id) { await loadJobs(); loadJob(true); }
  }
  async function openBoard(id) {
    const board = window.open('', '_blank');  // opened now, while the click still counts as the user's
    const found = await act('jobs/tensorboard', {id});
    if (!found || !found.port) { if (board) board.close(); return; }
    const url = `${location.protocol}//${location.hostname}:${found.port}/?runFilter=${encodeURIComponent(found.run)}#timeseries`;
    if (board) board.location.href = url; else window.open(url, '_blank');
  }
  // The curves (ECharts, vendor/echarts.min.js, loaded the first time they show): one chart per metric of the chosen
  // group, all on one step axis -- hovering reads every chart at that step, the wheel zooms and dragging pans them
  // together (the box icon zooms to a dragged range, ↺ shows all). The raw line is faint under the smoothed one
  // (TensorBoard's debiased moving average); the run's checkpoints are dots on it (filled once tested, orange the one
  // chosen); clicking a chart picks the checkpoint nearest that step for the result above.
  // TensorBoard's debiased moving average; with ``counts`` (how many episodes each point is) a point weighs that much,
  // so an epoch where one episode happened to end barely moves the line and one where a thousand did sets it.
  const smooth = (ys, weight, counts) => { let sum = 0, total = 0;
    return ys.map((y, i) => { const c = counts ? counts[i] || 0 : 1;
      sum = sum * weight + (1 - weight) * c * y; total = total * weight + (1 - weight) * c;
      return !weight ? y : total > 0 ? sum / total : y; }); };
  const num = v => Math.abs(v) < 1e-9 ? '0' : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : Math.abs(v) >= 1e-3 || !v ? v.toPrecision(3) : v.toExponential(2);
  let echartsReady = null;
  const loadECharts = () => echartsReady || (echartsReady = new Promise((resolve, reject) => {
    if (window.echarts) return resolve(window.echarts);
    const script = document.createElement('script');
    script.src = API + 'ui/vendor/echarts.min.js';
    script.onload = () => resolve(window.echarts); script.onerror = () => { echartsReady = null; reject(new Error('echarts')); };
    document.head.appendChild(script);
  }));
  const charts = new Map();  // tag -> {box, chart}
  const CHART_GROUP = 'rl-curves';
  function chartOption(curve, job) {
    const css = getComputedStyle(document.documentElement);
    const accent = css.getPropertyValue('--rl-accent').trim() || '#2e6edc', mute = '#8a919c', line = '#e6e8eb';
    const points = curve.points || [], xs = points.map(p => p[0]), raw = points.map(p => p[1]), counts = curve.episodes;
    const ys = smooth(raw, smoothing, counts);
    // a point of an episode metric: its size says how many episodes it is (1 small and faint, ~1000 large)
    const dot = c => 2.5 + .8 * Math.log10(1 + c);
    const sparse = xs.length <= 20;  // a dot per point only while there are few: early in a run every curve is short
    // the smoothed value at a step, between the logged points around it (so a mark sits on the line)
    const on = step => { if (!xs.length) return null; let i = 0; while (i < xs.length - 1 && xs[i + 1] < step) i++;
      if (i === xs.length - 1 || xs[i] >= step) return ys[i];
      return ys[i] + (ys[i + 1] - ys[i]) * (step - xs[i]) / (xs[i + 1] - xs[i]); };
    const tests = job.tests || {}, chosen = chosenStep(job), steps = (job.checkpoints || []).map(item => item.step);
    const all = xs.concat(steps), x0 = Math.min(0, ...all), x1 = all.length ? Math.max(1, ...all) : 1;  // from round 0
    const zoom = jobLook.zoom || [x0, x1];
    return {
      animation: false, textStyle: {fontFamily: 'inherit'},
      grid: {left: 46, right: 12, top: 10, bottom: 24},
      xAxis: {type: 'value', min: x0, max: x1, axisLine: {lineStyle: {color: line}}, axisTick: {show: false},
              axisLabel: {color: mute, fontSize: 10, hideOverlap: true}, splitLine: {show: false}},
      yAxis: [{type: 'value', scale: true, splitNumber: 3, axisLabel: {color: mute, fontSize: 10, formatter: v => Math.abs(v) >= 1e4 || (v && Math.abs(v) < 1e-3) ? v.toExponential(1) : String(+v.toPrecision(3))},
              splitLine: {lineStyle: {color: line}}},
              // the checkpoints' row along the bottom edge: its own fixed axis, not the curve's
              {type: 'value', min: 0, max: 1, show: false}],
      tooltip: {trigger: 'axis', axisPointer: {type: 'line', lineStyle: {color: mute, type: 'dashed'}},
                backgroundColor: 'rgba(255,255,255,.96)', borderColor: line, textStyle: {fontSize: 12, color: '#1d2127'},
                formatter: items => {
                  const smoothed = items.find(item => item.seriesId === 's'), original = items.find(item => item.seriesId === 'r');
                  const step = (smoothed || items[0]).value[0], saved = steps.includes(step);
                  const many = counts ? counts[xs.indexOf(step)] : null;
                  return `第 ${step} 轮${saved ? ' · 存档' : ''}${many != null ? ` · ${many} 个回合` : ''}<br><b>${num(smoothed ? smoothed.value[1] : items[0].value[1])}</b>` +
                    (original && smoothing ? ` <span style="color:${mute}">原始 ${num(original.value[1])}</span>` : '');
                }},
      // the box zoom is started from the chart's header (data-chart-zoom); the toolbox itself is kept out of sight
      toolbox: {right: -200, top: 0, itemSize: 12, showTitle: false, iconStyle: {borderColor: mute},
                feature: {dataZoom: {yAxisIndex: 'none', icon: {back: 'none'},
                  brushStyle: {color: 'rgba(46, 110, 220, .16)', borderColor: accent, borderWidth: 1}}}},
      dataZoom: [{type: 'inside', xAxisIndex: 0, filterMode: 'none', startValue: zoom[0], endValue: zoom[1]}],
      series: [
        {id: 'r', type: 'line', data: points, showSymbol: false, silent: true, lineStyle: {width: 1, color: accent, opacity: smoothing ? .22 : 0}},
        // a curve of few points (returns logged as episodes end) shows them, else a lone point is invisible
        // dots only when the points are few (sparse); a denser curve is a line
        {id: 's', type: 'line', showSymbol: sparse, symbol: 'circle', symbolSize: 3.5,
         data: xs.map((x, i) => counts && sparse ? {value: [x, ys[i]], symbol: 'circle', symbolSize: dot(counts[i]),
           itemStyle: {color: accent, opacity: counts[i] >= 10 ? 1 : .45, borderWidth: 0}} : [x, ys[i]]),
         lineStyle: {width: 1.5, color: accent},
         itemStyle: {color: accent},
         markLine: chosen === null ? {data: []} : {symbol: 'none', silent: true, label: {show: false},
           lineStyle: {color: '#e8590c', type: 'solid', width: 1, opacity: .6}, data: [{xAxis: chosen}]}},
        // checkpoints: short ticks on the bottom edge (blue once tested, grey not yet, orange the one chosen)
        {id: 'c', type: 'scatter', yAxisIndex: 1, z: 5, cursor: 'pointer', symbol: 'roundRect', symbolOffset: [0, -4],
         data: steps.map(step => {
           const done = tests[step] && tests[step].evaluation, chosenOne = step === chosen;
           return {value: [step, 0], symbolSize: chosenOne ? [4, 11] : [3, 8],
                   itemStyle: {color: chosenOne ? '#e8590c' : done ? accent : '#c3c8d0'}};
         })},
        // the chosen one's value: one small dot exactly on the line
        {id: 'p', type: 'scatter', z: 6, silent: true, symbolSize: 7,
         data: chosen !== null && on(chosen) !== null ? [[chosen, on(chosen)]] : [],
         itemStyle: {color: '#e8590c', borderColor: '#fff', borderWidth: 1.5}},
      ],
    };
  }
  function curvesHead(found) {
    const tabs = (found.groups || []).map(([key, label, count]) =>
      `<button data-curve-group="${esc(key)}" class="${found.group === key ? 'on' : ''}">${esc(label)}<small>${count}</small></button>`).join('');
    return `<div class="rl-seg">${tabs}</div>`;
  }
  const zoomChip = () => jobLook.zoom
    ? `<button class="rl-btn rl-zoomchip" data-zoom-reset title="显示全部（或双击曲线）">第 ${Math.round(jobLook.zoom[0])}–${Math.round(jobLook.zoom[1])} 轮<span>${I.x}</span></button>` : '';
  function drawHead() {
    const head = document.querySelector('#rl-train [data-curvehead]'), chip = document.querySelector('#rl-train [data-curvezoom]');
    const html = curvesHead((jobDetail && jobDetail.curves) || {}), zoom = zoomChip();
    if (head && head.dataset.html !== html) { head.innerHTML = html; head.dataset.html = html; }
    if (chip && chip.dataset.html !== zoom) { chip.innerHTML = zoom; chip.dataset.html = zoom; }
  }
  async function drawCharts() {
    const box = document.querySelector('#rl-train [data-chartbox]'), head = document.querySelector('#rl-train [data-curvehead]');
    if (!box || !jobDetail) return;
    const found = jobDetail.curves || {}, items = found.items || [];
    drawHead();
    let echarts;
    try { echarts = await loadECharts(); } catch (error) { box.innerHTML = '<div class="rl-rnote">图表库没有加载</div>'; return; }
    if (!items.length) {
      for (const [tag, entry] of charts) { entry.chart.dispose(); charts.delete(tag); }
      box.innerHTML = '<div class="rl-rnote">还没有记录</div>'; return;
    }
    box.querySelector(':scope > .rl-rnote')?.remove();
    const wanted = new Set(items.map(curve => curve.tag));
    for (const [tag, entry] of charts)
      if (!wanted.has(tag) || !entry.box.isConnected || entry.box.parentNode !== box) { entry.chart.dispose(); entry.box.remove(); charts.delete(tag); }
    items.forEach(curve => {
      let entry = charts.get(curve.tag);
      if (!entry) {
        const el = document.createElement('div');
        el.className = 'rl-chart' + (jobLook.wide.has(curve.tag) ? ' wide' : ''); el.dataset.tag = curve.tag;
        el.innerHTML = `<div class="hd"><span title="${esc(curve.tag)}">${esc(curve.label)}</span><b></b>
          <button class="rl-icon sm" data-chart-zoom="${esc(curve.tag)}" title="框选一段放大（双击曲线还原）">${I.search}</button>
          <button class="rl-icon sm" data-chart-wide="${esc(curve.tag)}" title="加宽 / 还原">${I.expand}</button></div><div class="rl-ec"></div>`;
        const chart = echarts.init(el.querySelector('.rl-ec'), null, {renderer: 'canvas'});
        chart.group = CHART_GROUP;
        chart.on('click', {seriesId: 'c'}, params => { jobLook.step = params.value[0]; renderTraining(); });
        chart.getZr().on('click', event => {
          if (event.target) return;  // a dot: handled above
          const [step] = chart.convertFromPixel({xAxisIndex: 0, yAxisIndex: 0}, [event.offsetX, event.offsetY]);
          const points = (jobDetail && jobDetail.checkpoints) || [];
          if (!points.length || !isFinite(step)) return;
          jobLook.step = points.reduce((best, item) => Math.abs(item.step - step) < Math.abs(best - step) ? item.step : best, points[0].step);
          renderTraining();
        });
        chart.getZr().on('dblclick', () => { if (jobLook.zoom) resetZoom(); });
        chart.on('datazoom', event => {
          // a box drawn with the toolbox: one range, then the plain wheel / drag again
          if ((event.batch || [event]).some(item => String(item.dataZoomId || '').includes('toolbox')))
            setTimeout(() => chart.dispatchAction({type: 'takeGlobalCursor', key: 'dataZoomSelect', dataZoomSelectActive: false}));
          // the range shown, whichever zoom (wheel, drag or a drawn box) set it
          const [start, end] = chart.getModel().getComponent('xAxis', 0).axis.scale.getExtent(), option = chart.getOption().xAxis[0];
          const whole = start <= option.min + 1e-9 && end >= option.max - 1e-9;
          const next = whole ? null : [start, end];
          if (JSON.stringify(next) === JSON.stringify(jobLook.zoom)) return;
          jobLook.zoom = next;
          drawHead();
        });
        entry = {box: el, chart};
        charts.set(curve.tag, entry);
      }
      box.appendChild(entry.box);  // keeps the group's order
      const ys = smooth((curve.points || []).map(p => p[1]), smoothing, curve.episodes);
      entry.box.querySelector('.hd b').textContent = ys.length ? num(ys[ys.length - 1]) : '';
      // only when what it shows changed: the page refreshes every 2 s, and setting the options again would end a
      // box being drawn or a zoom mode the user turned on
      const key = JSON.stringify([curve.points, smoothing, chosenStep(jobDetail), jobDetail.checkpoints,
                                  Object.keys(jobDetail.tests || {}).filter(step => jobDetail.tests[step].evaluation)]);
      if (entry.key !== key) {
        const option = chartOption(curve, jobDetail);
        // keep the tools' state, and a zoom the user chose; without one the range follows the run as it grows
        if (entry.key) { delete option.toolbox; if (jobLook.zoom) delete option.dataZoom; }
        entry.chart.setOption(option, {replaceMerge: ['series']});
        entry.key = key;
      }
    });
    echarts.connect(CHART_GROUP);
    if (!box.dataset.observed) {
      box.dataset.observed = '1';
      new ResizeObserver(() => { for (const entry of charts.values()) entry.chart.resize(); }).observe(box);
    }
  }
  function resetZoom() {
    jobLook.zoom = null;
    for (const entry of charts.values()) {
      const zooms = entry.chart.getOption().dataZoom || [];
      zooms.forEach((zoom, index) => entry.chart.dispatchAction({type: 'dataZoom', dataZoomIndex: index, start: 0, end: 100}));
    }
    drawCharts();
  }
  // The checkpoint the result shows: the one chosen, else the last.
  function chosenStep(job) {
    const points = job.checkpoints || [];
    if (jobLook.step !== null && points.some(item => item.step === jobLook.step)) return jobLook.step;
    return points.length ? points[points.length - 1].step : null;
  }
  const sizeOf = bytes => bytes >= 1 << 30 ? `${(bytes / (1 << 30)).toFixed(1)} GB` : bytes >= 1 << 20 ? `${(bytes / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
  function resultHtml(job) {
    const points = job.checkpoints || [], step = chosenStep(job), testing = testingOf(job);
    const test = step !== null ? (job.tests || {})[step] : null;
    const e = test ? test.evaluation : (points.length ? null : job.evaluation);
    const video = test ? test.video && `step=${step}&v=${test.ended || ''}` : (!points.length && job.video ? 'v=' : '');
    if (!points.length && !e && !video) return '';
    const [x0, x1] = points.length > 1 ? [points[0].step, points[points.length - 1].step] : [0, 1];
    const track = points.length ? `<div class="rl-ckpts" title="存下的权重：点一个看它的测试">${points.map(item => {
        const left = points.length > 1 ? 100 * (item.step - x0) / (x1 - x0) : 100;
        const done = (job.tests || {})[item.step] && job.tests[item.step].evaluation;
        return `<button data-ckpt="${item.step}" class="${done ? 'done' : ''}${item.step === step ? ' on' : ''}" style="left:${left}%" title="第 ${item.step} 轮${item.full ? ' · 完整存档' : ''}"></button>`;
      }).join('')}</div>` : '';
    const here = points.find(item => item.step === step);
    const total = points.reduce((sum, item) => sum + item.size, 0);
    const running = testing && testing.step === step;
    // a checkpoint can also be tested while the run still trains (a second simulation beside it), one test at a time
    const trainingNow = isLive(job.status) && job.phase === 'train' && !testingOf(job);
    const action = !here || (busyJob(job) && !trainingNow) ? ''
      : `<button class="rl-btn" data-test-step="${step}"${trainingNow ? ' title="训练继续进行；测试另跑一两个回合，物理在 CPU 上，只有画面占约 1 GB 显存"' : ''}>${test ? '重新测试' : '测试'}</button>`;
    const head = `<h4>结果${here ? `<span class="rl-psub">第 ${step} 轮${here.full === false ? ' · 仅权重' : ''}</span>` : ''}
      ${track}<span class="rl-psub" title="这次运行存下的权重">${points.length ? `${points.length} 个存档 · ${sizeOf(total)}` : ''}</span>${action}${here && !busyJob(job) && !((jobs && jobs.jobs) || []).some(other => busyJob(other))
        ? `<button class="rl-btn" data-job-from="${step}" title="以这一轮的权重为起点，按项目现在的任务与设置再训练">接着训练</button>` : ''}${here
        ? `<a class="rl-btn" download href="${API}api/jobs/download?id=${encodeURIComponent(job.id)}&step=${step}" title="这一轮的权重与调用代码（zip，内含 run_policy.py，只需 torch）">下载</a>` : ''}</h4>`;
    let body;
    if (e || video) {
      // Four boxes: how the episodes ended, their return, length and how many there were. An episode ends one of three
      // ways: success (the task's goal held), failure (it fell, dropped...) or its time ran out -- so the success and
      // failure rates need not add up to 100%. A task without success (tracking commands) only fails or runs out.
      const pct = v => v < .0005 ? '0%' : `${(100 * v).toFixed(v < .1 ? 1 : 0)}%`;
      const canWin = job.has_success !== false, done = e && e.num_trajectories;
      const timeout = done ? Math.max(0, 1 - (canWin ? e.success_once || 0 : 0) - (e.fail_once || 0)) : null;
      const box = (value, label, sub = '', tip = '') => `<div class="rl-stat"${tip ? ` title="${esc(tip)}"` : ''}><b>${value}</b><span>${label}</span>${sub ? `<em>${sub}</em>` : ''}</div>`;
      const one = e && e.quick && e.num_trajectories === 1 ? e.episodes[0] : null;
      // the time running out: short of the goal for a task that can succeed, the whole way for one that only can fail
      const OUT = canWin ? '超时' : '跑完全程';
      const END = {success: '成功', failure: '失败', timeout: OUT, ended: '结束'};
      const ending = !done ? '' : one
        ? box(END[one.end] || one.end, '这个回合', '', canWin ? '成功：达到任务目标；失败：摔倒等失败条件；超时：到回合时长还没完成'
          : '这个任务没有成功判定：没有失败（摔倒等）就跑完全程')
        : canWin
          ? box(pct(e.success_once || 0), '成功', `失败 ${pct(e.fail_once || 0)} · 超时 ${pct(timeout)}`, '每个回合以三种方式之一结束：成功、失败（摔倒等）或超时（到回合时长还没完成）')
          : box(pct(e.fail_once || 0), '失败', `跑完全程 ${pct(timeout)}`, '这个任务没有成功判定（跟踪命令）：回合要么失败（摔倒等），要么跑完全程');
      const big = e ? [ending,
        e.return != null ? box(num(e.return), '回报', '每回合平均', '每回合得到的奖励总和') : '',
        e.episode_len != null ? box(e.episode_len.toFixed(0), '回合步数', '平均') : '',
        done ? box(e.num_trajectories.toFixed(0), e.quick ? '快速测试' : '评估', '个回合', e.quick ? '一个环境跑一两个回合看看效果' : '多个环境的完整评估') : ''].join('') : '';
      const kv = (label, v, title = '') => `<div class="rl-kv"${title ? ` title="${esc(title)}"` : ''}><span>${esc(label)}</span><b>${(+v).toPrecision(3)}</b></div>`;
      const extra = e ? Object.entries(e).filter(([k]) => k.startsWith('task/') && !k.startsWith('task/reward/'))
        .map(([k, v]) => kv((job.reward_labels || {})[k] || k.slice(5), v)).join('') : '';
      const paid = e ? Object.entries(e).filter(([k]) => k.startsWith('task/reward/'))
        .map(([k, v]) => kv((job.reward_labels || {})[k] || k.slice(12), v, '每回合平均得分')).join('') : '';
      // the rest of what was measured, folded away
      const more = extra || paid ? `<details class="rl-more"><summary>全部指标</summary>${extra ? `<div class="rl-kvs">${extra}</div>` : ''}${paid ? `<h5 class="rl-kvh">每回合得分</h5><div class="rl-kvs">${paid}</div>` : ''}</details>` : '';
      // a quick look beside a full evaluation: one line of how its episodes ended (the video is its)
      const look = test && test.quick && test.quick.episodes ? (() => {
        const q = test.quick, tally = {};
        q.episodes.forEach(item => { tally[item.end] = (tally[item.end] || 0) + 1; });
        const said = Object.entries(tally).map(([end, n]) => `${({success: '成功', failure: '失败', timeout: canWin ? '超时' : '跑完全程'})[end] || end} ${n}`).join('、');
        return `<div class="rl-rnote">快速测试 ${q.num_trajectories} 个回合：${said}，回报 ${num(q.return)}（视频是这次的）</div>`; })() : '';
      const later = e && e.shared_changed && e.shared_changed.length
        ? `<div class="rl-rnote" title="${esc(e.shared_changed.join('、'))}">训练之后共享代码改过（${e.shared_changed.length} 个文件），行为可能与训练时略有不同</div>` : '';
      body = `<div class="rl-resbody"><div class="rl-resnum">${big ? `<div class="rl-stats">${big}</div>` : '<div class="rl-rnote">没有评估结果</div>'}${look}${later}${more}</div>
        ${video ? `<video class="rl-video" controls loop muted autoplay preload="metadata" src="${API}api/jobs/video?id=${encodeURIComponent(job.id)}&${video}"></video>` : '<div class="rl-video none">没有录像</div>'}</div>`;
    } else if (running) {
      body = `<div class="rl-rempty">${esc(PHASE_STATUS_TEST[testing.phase] || '准备')}中…</div>`;
    } else {
      body = `<div class="rl-rempty">${test && test.error ? esc(test.error) : '还没有测试'}</div>`;
    }
    return `<section class="rl-tcard rl-result">${head}${body}</section>`;
  }
  const PHASE_STATUS_TEST = {evaluate: '评估', record: '运行一回合并录像'};
  // A run that started from another's weights names it: that run's time and the epoch.
  const startOf = init => { const from = ((jobs && jobs.jobs) || []).find(item => item.id === init.job);
    return `${from ? whenOf(from.created) : init.job} 第 ${init.step} 轮`; };
  function jobHtml(job) {
    const phases = (jobs && jobs.phases) || [], running = isLive(job.status);
    const steps = phases.filter(([key]) => job.phases[key]).map(([key, label]) => {
      const phase = job.phases[key], took = phase.started ? clockOf((phase.ended || Date.now() / 1000) - phase.started) : '';
      return `<div class="rl-step ${phase.status}"><i></i><b>${label}</b><span>${PHASE_STATUS[phase.status] || phase.status}${took ? ' · ' + took : ''}</span></div>`;
    }).join('<span class="rl-stepline"></span>');
    const progress = job.progress && job.phases.train && job.phases.train.status === 'running'
      ? `<div class="rl-jprog"><div class="rl-bar"><i style="width:${Math.round(100 * job.progress.step / job.progress.total)}%"></i></div>
          <span>第 ${job.progress.step} / ${job.progress.total} 轮</span></div>` : '';
    const head = `<div class="rl-jhead"><h3>运行 ${whenOf(job.created)}</h3>
      <span class="rl-badge ${job.status}">${JOB_STATUS[job.status] || job.status}</span><span class="rl-psub">${durationOf(job)}${job.server ? ` · ${esc(job.server)}` : ' · 本机'}${job.init ? ` · 起点：${esc(startOf(job.init))}` : ''}</span>
      <span class="grow"></span>
      ${busyJob(job) ? `<button class="rl-btn danger" data-job-stop="${esc(job.id)}">停止</button>` : ''}</div>
      <div class="rl-steps">${steps}</div>${progress}
      ${job.error ? `<div class="rl-jerror">${esc(job.error)}</div>` : ''}
      ${!job.error && job.quiet > 300 ? `<div class="rl-jerror warn">日志已 ${Math.floor(job.quiet / 60)} 分钟没有更新，训练可能卡住了：展开日志看最后的输出，必要时停止</div>` : ''}`;
    const result = resultHtml(job);
    const found = job.curves || {};
    const curves = (found.groups || []).length ? `<section class="rl-tcard rl-curves"><h4>曲线<span class="rl-curvehead" data-curvehead></span>
        <span class="rl-cright"><span data-curvezoom></span><span class="rl-clbl">平滑</span>${nf('smooth', smoothStart, {step: 0.05, digits: 2})}
        <button class="rl-btn" data-job-board title="这个项目的全部运行，可对比">TensorBoard</button></span></h4>
      <div class="rl-charts" data-chartbox></div></section>`
      // training but nothing logged yet: the environments are still starting, the first epoch's numbers come next
      : job.phases && job.phases.train && ['pending', 'running'].includes(job.phases.train.status) && busyJob(job)
        ? `<section class="rl-tcard rl-curves"><h4>曲线</h4><div class="rl-rempty">${job.phases.train.status === 'running'
          ? '正在启动仿真和训练进程，第一轮训练结束后出现曲线（通常 1–2 分钟）' : '训练开始后出现曲线'}</div></section>` : '';
    const phaseLabel = job.log_label || (phases.find(([key]) => key === job.log_phase) || [])[1] || '';
    // Folded by default (its last line shows); opened or folded by its title, remembered by the browser.
    const lastLine = (job.log || '').trimEnd().split('\n').pop() || '';
    const log = `<section class="rl-tcard rl-logcard${logOpen ? ' open' : ''}"><h4 data-log-toggle title="${logOpen ? '收起' : '展开'}日志">
      <i class="rl-fold">${I.chev}</i><span class="rl-logname">日志</span><span class="rl-psub">${esc(phaseLabel)}</span>
      ${logOpen ? '<span class="grow"></span>' : `<span class="rl-logtail" title="${esc(lastLine)}">${esc(lastLine)}</span>`}
      ${job.commands && job.commands[job.log_phase] ? `<button class="rl-link" data-copy="${esc(job.commands[job.log_phase])}">复制命令</button>` : ''}</h4>
      ${logOpen ? `<pre class="rl-log">${esc(job.log || '')}</pre>` : ''}</section>`;
    return {head, result, curves, log};
  }
  function patch(box, key, html) {  // only what changed: a playing video or a scrolled log stays as it is
    let node = box.querySelector(`[data-part="${key}"]`);
    if (!node) { node = document.createElement('div'); node.dataset.part = key; box.appendChild(node); }
    if (node.dataset.html !== html) {
      const log = node.querySelector('.rl-log'), atEnd = !log || log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
      node.innerHTML = html; node.dataset.html = html;
      const fresh = node.querySelector('.rl-log'); if (fresh && atEnd) fresh.scrollTop = fresh.scrollHeight;
    }
  }
  // A server: where it is and the workspace there; 检查 reads (over SSH, with the key) whether a run can go there.
  const SERVER_FIELDS = [['name', '名称', 'lab'], ['host', '地址', '10.0.0.5'], ['port', '端口', '22'], ['user', '用户名', '默认同本机'],
    ['workspace', '远端工作区', '/data/rlinf-workspace'], ['key', '私钥文件', '默认 ~/.ssh 里的']];
  function serverHtml(name) {
    const item = ((jobs && jobs.servers) || []).find(entry => entry.name === name) || {port: 22};
    const fields = SERVER_FIELDS.map(([key, label, hint]) => `<label class="rl-tcell${key === 'workspace' || key === 'key' ? ' wide' : ''}"><span>${label}</span>
      <input class="rl-text" data-srv="${key}" value="${esc(item[key] ?? '')}" placeholder="${esc(hint)}" spellcheck="false"></label>`).join('');
    const check = serverCheck && serverCheck.name === name ? serverCheck : null;
    const result = !check ? '' : check.pending ? '<div class="rl-srvres"><span class="rl-psub">检查中…</span></div>'
      : `<div class="rl-srvres ${check.ok ? 'ok' : 'bad'}"><b>${check.ok ? '可以运行' : '还不能运行'}</b>
        ${check.gpus && check.gpus.length ? `<span>${check.gpus.map(esc).join('，')}</span>` : ''}
        ${check.commit ? `<span>代码 ${esc(check.commit.slice(0, 8))}</span>` : ''}
        ${(check.problems || []).map(problem => `<div class="rl-srvprob">${esc(problem)}</div>`).join('')}</div>`;
    return `<section class="rl-tcard rl-server"><h4>${name ? esc(name) : '添加服务器'}<span class="grow"></span>
        ${name ? `<button class="rl-btn" data-srv-check>检查</button><button class="rl-btn danger" data-srv-remove>删除</button>` : ''}
        <button class="rl-btn primary" data-srv-save>${name ? '保存' : '添加'}</button></h4>
      <div class="rl-tcells">${fields}</div>${result}</section>`;
  }
  async function saveServer() {
    const values = {}; document.querySelectorAll('#rl-train [data-srv]').forEach(input => { values[input.dataset.srv] = input.value.trim(); });
    const previous = jobView.slice(7);
    const saved = await act('jobs/server_add', {...values, port: +values.port || 22, previous});
    if (!saved || !saved.name) return;
    await loadJobs(); jobView = 'server:' + saved.name; if (store) store.setItem('rl.jobView', jobView);
    checkServer(saved.name);
  }
  async function checkServer(name) {
    serverCheck = {name, pending: true}; renderTraining();
    const found = await act('jobs/server_check', {name});
    serverCheck = {name, ...(found || {ok: false, problems: ['检查失败']})}; renderTraining();
  }
  function renderTraining() {
    const box = $('rl-train');
    if (mainTab !== 'train' || !training || !training.fields) return;
    if (interacting || !$('rl-pop').hidden || (box.contains(document.activeElement) && document.activeElement.matches('input, textarea'))) {
      renderTraining.pending = true; return;
    }
    renderTraining.pending = false;
    const list = (jobs && jobs.jobs) || [], active = list.find(job => isLive(job.status));
    if (!box.querySelector('.rl-tlay')) box.innerHTML = `<div class="rl-tlay"><div class="rl-thead"></div><nav class="rl-trail"></nav><div class="rl-tmain"></div></div>`;
    const dirty = (ui && ui.dirty) || training.dirty;
    const start = active
      ? `<button class="rl-btn primary" data-job-view="${esc(active.id)}" title="这个项目正在训练">训练中…</button>`
      : `<button class="rl-btn primary" data-job-start ${jobs && jobs.project ? '' : 'disabled title="新项目先保存"'}>${I.play}<span>${dirty ? '保存并开始训练' : '开始训练'}</span></button>`;
    const servers = (jobs && jobs.servers) || [];
    dropScope('th');
    const where = servers.length && !active ? `<span class="rl-where"><em>运行在</em>${dd([['', '本机'], ...servers.map(item => [item.name, item.name, item.host])], runAt,
      value => { runAt = value; if (store) store.setItem('rl.runAt', value); renderTraining(); }, {scope: 'th', search: false})}</span>` : '';
    patch(box.querySelector('.rl-thead'), 'h', `<h3>训练</h3><span class="rl-psub">${esc(training.recipe || 'train.yaml')}</span>${codeLink((training.recipe || 'train.yaml').split('/').pop())}
      <span class="grow"></span>${dirty ? '<span class="rl-pdirty">未保存</span>' : ''}${where}${start}`);
    const rail = `<button class="rl-titem${jobView === 'settings' ? ' on' : ''}" data-job-view="settings">${I.network}<span>训练设置</span></button>
      <div class="rl-tgroup">运行记录</div>` + (list.length ? list.map(job => {
        const progress = job.progress && job.phase === 'train' ? ` · ${job.progress.step}/${job.progress.total}` : '';
        const phase = isLive(job.status) && job.phase ? (jobs.phases.find(([key]) => key === job.phase) || [])[1]
          : job.testing ? '测试中' : JOB_STATUS[job.status];
        return `<button class="rl-titem run${jobView === job.id ? ' on' : ''}" data-job-view="${esc(job.id)}">
          <i class="rl-dot ${job.testing ? 'running' : job.status}"></i><span>${whenOf(job.created)}</span><em>${esc(phase || '')}${progress}${job.server ? ` · ${esc(job.server)}` : ''}${job.origin === 'terminal' ? ' · 终端' : ''}</em></button>`;
      }).join('') : '<div class="rl-tnone">还没有运行</div>')
      + `<div class="rl-tgroup">服务器</div>` + ((jobs && jobs.servers) || []).map(item =>
        `<button class="rl-titem srv${jobView === 'server:' + item.name ? ' on' : ''}" data-job-view="server:${esc(item.name)}">${I.cube}<span>${esc(item.name)}</span>
          <em>${esc(item.user ? item.user + '@' : '')}${esc(item.host)}</em></button>`).join('')
      + `<button class="rl-titem add${jobView === 'server:' ? ' on' : ''}" data-job-view="server:">${I.plus}<span>添加服务器</span></button>`;
    patch(box.querySelector('.rl-trail'), 'r', rail);
    const main = box.querySelector('.rl-tmain');
    if (jobView === 'settings') {
      if (main.dataset.view !== 'settings') { main.innerHTML = ''; main.dataset.view = 'settings'; }
      dropScope('rg');
      patch(main, 's', settingsHtml());
      return;
    }
    if (jobView.startsWith('server:')) {
      if (main.dataset.view !== jobView) { main.innerHTML = ''; main.dataset.view = jobView; }
      patch(main, 'v', serverHtml(jobView.slice(7)));
      return;
    }
    if (main.dataset.view !== jobView) { main.innerHTML = ''; main.dataset.view = jobView; }
    if (jobLook.id !== jobView) { jobLook = {id: jobView, step: null, zoom: null, wide: jobLook.wide}; smoothStart = smoothing; }
    if (!jobDetail || jobDetail.id !== jobView) { patch(main, 'head', '<div class="rl-rnote">读取中…</div>'); return; }
    const parts = jobHtml(jobDetail);
    for (const key of ['head', 'result', 'curves', 'log']) patch(main, key, parts[key]);
    drawCharts();
  }
  // A setting train.yaml does not have yet: typed once, then it is a number field like the others.
  $('rl-train').addEventListener('change', event => {
    const input = event.target.closest('input[data-train-json]');
    if (input) editTraining({op: 'set', name: input.dataset.trainJson, value: input.value});
  });
  $('rl-train').addEventListener('click', event => {
    const toggle = event.target.closest('[data-train-bool]');
    if (toggle) return editTraining({op: 'set', name: toggle.dataset.trainBool, value: !toggle.classList.contains('on')});
    if (event.target.closest('[data-log-toggle]') && !event.target.closest('button')) {
      logOpen = !logOpen; if (store) store.setItem('rl.logOpen', logOpen ? '1' : '0');
      return renderTraining();
    }
    const button = event.target.closest('#rl-train button');
    if (!button) return;
    const remove = button.dataset.randRemove;
    if (remove !== undefined) return editTraining({op: 'remove', index: +remove});
    if (button.dataset.tier) return editTraining({op: 'tier', name: button.dataset.tier});
    if (button.dataset.sim) { const [name, value] = button.dataset.sim.split(':'); return editTraining({op: 'simulation', name, value}); }
    if (button.dataset.gpu !== undefined) {  // at least one stays chosen
      const gpus = new Set(training.hardware.gpus), gpu = +button.dataset.gpu;
      gpus.has(gpu) ? gpus.delete(gpu) : gpus.add(gpu);
      return gpus.size ? editTraining({op: 'gpus', gpus: [...gpus]}) : undefined;
    }
    if (button.dataset.jobView) return showJob(button.dataset.jobView);
    if (button.dataset.jobStart !== undefined) return startTraining();
    if (button.dataset.jobStop) return confirmStop(button.dataset.jobStop);
    if (button.dataset.testStep) return testStep(+button.dataset.testStep);
    if (button.dataset.jobFrom) return confirmFrom(jobView, +button.dataset.jobFrom);
    if (button.dataset.ckpt) { jobLook.step = +button.dataset.ckpt; return renderTraining(); }
    if (button.dataset.zoomReset !== undefined) return resetZoom();
    if (button.dataset.fitEnvs) return editTraining({op: 'set', name: 'total_num_envs', value: +button.dataset.fitEnvs});
    if (button.dataset.chartZoom) {  // the next drag on that chart draws the range to zoom to
      const entry = charts.get(button.dataset.chartZoom);
      if (entry) entry.chart.dispatchAction({type: 'takeGlobalCursor', key: 'dataZoomSelect', dataZoomSelectActive: true});
      return;
    }
    if (button.dataset.chartWide) {
      const tag = button.dataset.chartWide, entry = charts.get(tag);
      if (jobLook.wide.has(tag)) jobLook.wide.delete(tag); else jobLook.wide.add(tag);
      if (entry) { entry.box.classList.toggle('wide', jobLook.wide.has(tag)); entry.chart.resize(); }
      return;
    }
    if (button.dataset.jobBoard !== undefined) return openBoard(jobView);
    if (button.dataset.curveGroup) {
      curveGroup = button.dataset.curveGroup; if (store) store.setItem('rl.curveGroup', curveGroup);
      jobLook.zoom = null;
      return loadJob(true);
    }
    if (button.dataset.srvSave !== undefined) return saveServer();
    if (button.dataset.srvCheck !== undefined) return checkServer(jobView.slice(7));
    if (button.dataset.srvRemove !== undefined) {
      const name = jobView.slice(7);
      return dialog('删除服务器', `<p>只删掉登记（${esc(name)}），服务器上的文件和已拷回的记录都不动。</p>`, [
        ['取消', '', closeDialog], ['删除', 'danger', async () => { closeDialog(); await act('jobs/server_remove', {name}); await loadJobs(); showJob('settings'); }]]);
    }
    if (button.dataset.copy) { navigator.clipboard?.writeText(button.dataset.copy).then(() => toast('已复制命令'), () => toast(button.dataset.copy)); }
  });
  function confirmFrom(id, step) {
    dialog('接着训练', `<p>以第 ${step} 轮的权重为起点，按项目现在的任务、奖励和训练设置新开一次训练；优化器和轮数从头开始。</p>
      <p>任务、奖励可以改；策略的输入和动作要和那次一样，否则启动时报错。</p>`, [
      ['取消', '', closeDialog], ['开始', 'primary', async () => {
        closeDialog();
        const settled = await settleUnsaved('接着训练', '训练上次保存的版本，修改留在编辑器里');
        if (!settled) return;
        const job = await act('jobs/start', {server: runAt || null, from: id, step, saved_only: settled === 'discard'});
        if (job && job.id) { await loadJobs(); showJob(job.id); }
      }]]);
  }
  function confirmStop(id) {
    dialog('停止训练', '<p>停止后这次运行不会继续，已经存下的检查点保留。</p>', [
      ['取消', '', closeDialog], ['停止', 'danger', async () => { closeDialog(); await act('jobs/stop', {id}); await loadJobs(); loadJob(true); }]]);
  }
  function sceneSections(s) {
    // The policy as one card: what it reads, then (an arrow) the robots it drives. With two layers the card
    // holds both in order, an arrow between them (its tooltip: what the first hands the second, from policy.py).
    const out = [], layers = s.components, two = layers.length > 1;
    if (!layers.length) {  // a blank project: no policy until a model is added
      const ready = (s.drivable || s.robots || []).length > 0;  // robots a policy could drive (it has none yet)
      out.push(['policy', `<span class="mod">${I.network}</span>策略 ${codeLink('policy.py')}`, `<button class="rl-btn wide subtle above" data-act="add_model"${ready ? '' : ' disabled'}
        title="${ready ? '新建一层策略，用标准网络：读哪些输入在它的卡片里选，驱动场景里的机器人' : '先添加机器人'}">${I.plus}<span>添加模型</span></button>
        ${ready ? '' : '<div class="rl-hint">先添加机器人，策略才有要控制的对象</div>'}`]);
      out.push(['task', `<span class="mod">${I.target}</span>任务 ${codeLink('task.py')}`, taskCard(s)]);
      return out;
    }
    const arrow = dashed => `<svg viewBox="0 0 12 30" width="12" height="30"><path d="M6 2v24" stroke="currentColor" stroke-width="2"
        stroke-linecap="round"${dashed ? ' stroke-dasharray="3 4"' : ''}/><path d="M1.5 21.5 6 27l4.5-5.5" fill="none" stroke="currentColor"
        stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const flow = (c, tip, on = true) => `<div class="rl-flow${on ? '' : ' off'}" style="--c:${roleVar(c.role)}" title="${esc(tip)}">${arrow(!on)}</div>`;
    const between = (c, next) => {
      if (!next.inputs.some(g => g.key === c.role && g.read))
        return flow(c, `${roleName(next.role)} 没有读 ${roleName(c.role)} 的结果：在它的“添加输入…”中加上 ${roleName(c.role)}`, false);
      const r = c.returns || {}, parts = r.parts || [];
      const tip = parts.length
        ? `${roleName(c.role)} 的 forward 返回字典：` + parts.map(p => `${p}${r.notes && r.notes[p] ? `（${r.notes[p]}）` : ''}`).join('、')
          + `；${roleName(next.role)} 读 obs.${c.role}.<名字>`
        : `${roleName(c.role)} 的 forward 返回的张量；${roleName(next.role)} 读 obs.${c.role}.output。让它返回字典（每项后面写 # 说明），这里就会显示各部分的名字和说明`;
      return flow(c, tip);
    };
    const card = c => {
      const marked = s.lens === 'observe' && s.role === c.role;
      const eye = `<button class="rl-icon sm${marked ? ' on' : ''}" data-reads="${c.role}" title="在场景中标出它读取的物体"
          style="${marked ? `background:${roleVar(c.role)}` : ''}">${I.eye}</button>`;
      const tag = `<span class="tag${c.trained ? ' hot' : ''}">${c.trained ? '🔥 训练' : '固定'}</span>`;
      const period = `<span class="rl-period" title="多久算一次（秒）"><span class="rl-lbl">每</span>${nf(`period:${c.role}`, +c.period, {step: .01, digits: 3, unit: 's'})}</span>`;
      const head = two
        ? `<div class="top"><i style="background:${roleVar(c.role)}"></i><strong>${esc(roleName(c.role))}</strong>${tag}<span class="grow"></span>${period}${eye}</div>`
        : `<div class="top">${tag}<span class="grow"></span>${period}${eye}</div>`;
      // The inputs first, then the network they feed, then the arrow to the robots it drives.
      return `<div class="rl-comp">${head}${inputList(c)}</div>` + modelCard(c, s);
    };
    const last = layers[layers.length - 1];
    const driven = s.robots.filter(r => r.mode !== 'none');
    const targets = s.robots.length ? flow(last, `${roleName(last.role)} 的动作经 policy.py 的 decode_action 换成每台机器人各关节的目标，`
        + '按这里选的方式（位置 / 速度 / 力矩）下发；“不控制”的机器人保持默认姿态', driven.length > 0)
      + `<div class="rl-comp rl-targets"><div class="top"><strong>控制对象</strong><span class="grow"></span>${codeLink('policy.py', 'decode_action')}</div>${s.robots.map(r =>
        `<div class="rl-robot${r.mode === 'none' ? ' none' : ''}"><span class="ico">${svg(ICON.robot)}</span>
          <span class="nm" data-path="${esc(r.path || '')}">${esc(r.key)}</span><em>${r.joints ? `${r.joints} 个关节${r.followers ? ` +${r.followers} 联动跟随` : ''}` : ''}</em>
          ${dd(MODES, r.mode, mode => act('outliner/mode', {id: 'entity:' + r.path, mode}), {disabled: !s.automatic || !r.path})}</div>`).join('')}</div>` : '';
    const train = two ? `<div class="rl-field"><span class="rl-lbl">训练</span><div class="rl-seg">${layers.map(c =>
      `<button data-train="${c.role}" class="${c.trained ? 'on' : ''}">${c.trained ? '🔥 ' : ''}${esc(roleName(c.role))}</button>`).join('')}</div></div>` : '';
    const shape = !s.layered ? '' : two
      ? `<button class="rl-btn wide subtle above" data-act="merge_policy" title="去掉 ${esc(layers[0].role)}，只留 ${esc(last.role)}">${I.x}<span>去掉 ${esc(layers[0].role)}</span></button>`
      : `<button class="rl-btn wide subtle above" data-act="split_policy" title="加一层上层规划：不直接控制机器人，把目标、路径或指令交给下一层">${I.plus}<span>增加一层…</span></button>`;
    out.push(['policy', `<span class="mod">${I.network}</span>策略 ${codeLink('policy.py')}`, shape + train + layers.map((c, i) => card(c) + (layers[i + 1] ? between(c, layers[i + 1]) : '')).join('') + targets]);
    out.push(['task', `<span class="mod">${I.target}</span>任务 ${codeLink('task.py')}`, taskCard(s)]);
    return out;
  }
  // A component's inputs as one list: the entities it reads, then what it reads from outside the scene (the
  // simulation, earlier components). Each group unfolds in place to tick its quantities; the arrow opens the
  // entity's own properties. Entities it does not read yet come from "添加".
  // Inputs added but with nothing ticked yet are kept per project, so a reload does not take them away.
  const addedKey = () => 'rl.inputs.added.' + ((ui && ui.project) || '');
  const inputsOpen = new Set(JSON.parse((store && store.getItem('rl.inputs')) || '[]')), inputsAdded = new Set();
  let inputsAddedFor = null;
  function addedInputs() {
    if (inputsAddedFor !== addedKey()) {
      inputsAddedFor = addedKey(); inputsAdded.clear();
      for (const id of JSON.parse((store && store.getItem(inputsAddedFor)) || '[]')) inputsAdded.add(id);
    }
    return inputsAdded;
  }
  function inputList(c) {
    // What it reads, and what was just added; the rest (unread entities, the simulation's gravity, other
    // components' outputs) waits in 添加输入.
    const shown = c.inputs.filter(g => g.read || addedInputs().has(`${c.role}|${g.key}`));
    // A layer that reads its own name reads its previous actions: the group is the layer itself, its row says what.
    const groupName = g => g.path ? g.label : g.key === c.role ? `${roleName(g.key)}（自己）` : roleName(g.key);
    const more = c.inputs.filter(g => !shown.includes(g)).map(g => [g.key, g.key === c.role && !g.path ? `${groupName(g)} 上一步的动作` : groupName(g)]);
    const add = more.length ? dd(more, null, key => { inputsAdded.add(`${c.role}|${key}`); inputsOpen.add(`${c.role}|${key}`);
      saveInputs(); renderInspector(); }, {placeholder: '添加输入…'}) : '';
    return `<div class="rl-sub">输入</div><div class="rl-inputs">${shown.map(g => {
      const id = `${c.role}|${g.key}`, open = inputsOpen.has(id);
      const head = `<div class="rl-ig${g.read ? '' : ' none'}" data-group="${esc(id)}" title="${esc(g.path || g.key)}">
        <span class="caret${open ? ' open' : ''}">${I.caret}</span><span class="ico">${g.path ? svg(ICON[g.icon] || ICON.box) : g.key === 'simulation' ? svg(ICON.sim)
          : `<i style="background:${roleVar(g.key)}"></i>`}</span>
        <span class="nm">${esc(groupName(g))}</span><b>${g.read}/${g.rows.length}</b>
        ${g.path ? `<button class="rl-icon sm" data-path="${esc(g.path)}" data-show title="打开它的属性">${I.open}</button>` : '<span class="rl-icon sm"></span>'}
        <button class="rl-icon sm" data-drop="${esc(id)}" title="不再读取它（取消它的全部量）">${I.x}</button></div>`;
      // A read quantity also says how many of its latest frames the layer keeps (history): obs gains a time axis.
      const rows = open ? g.rows.map(q => { const shape = q.enabled && q.frames > 1 ? withFrames(q.shape, q.frames) : q.shape;
        return `<div class="rl-iq" data-extra="${esc(q.key)}" data-role="${c.role}" data-on="${q.enabled ? 1 : 0}"
          title="obs.${esc(q.key)} · ${esc([q.label, shape, q.unit, q.description].filter(Boolean).join(' · '))}"><span class="nm">${esc(g.path ? short(q.label || q.name).replace(/（.*）/, '') : extraLabel({...q, group: g.key}, c.role))}</span>
          <em>${esc([shape, q.unit].filter(Boolean).join(' '))}</em>${q.enabled ? `<span class="rl-hist" title="保留最近几帧（history）：1 = 只读当前一帧；N 帧时 obs 多一维时间，从旧到新，复位后用第一帧补齐">${nf(`hist:${c.role}:${q.key}`, q.frames || 1, {step: 1, digits: 0, unit: '帧'})}</span>` : ''}<span class="rl-tick${q.enabled ? ' on' : ''}" style="${q.enabled ? `background:${roleVar(c.role)}` : ''}"></span></div>`; }).join('') : '';
      // Its earlier inputs are not here: each input keeps its own frames on its row.
      const hint = open && g.key === c.role && !g.path
        ? '<div class="rl-ihint">之前的输入：在各输入行把“帧”调大</div>' : '';
      return head + rows + hint;
    }).join('') || `<span class="rl-none">${add ? '还没有输入' : '场景里还没有可读的东西：先添加机器人或物体'}</span>`}${add ? `<div class="rl-iadd">${add}</div>` : ''}</div>`;
  }
  // The network of the trained layer, under the inputs it reads: which model class policy.py provides, the preset that
  // wrote it, and the train.yaml values that policy and the value network PPO adds share (hidden_dims, action_std).
  function modelCard(c, s) {
    const n = s.network || {}, p = n.preset || {}, t = n.training || {};
    const head = '<div class="top"><strong>模型</strong></div>';
    // One list of networks: the classes policy.py has (the one a preset wrote goes by the preset's name), then the presets
    // not written yet -- choosing one writes policy.py. Only what this layer can run is listed (a fixed layer gets none
    // of the presets: they write the trained layer's network).
    const generated = p.name && n.state === 'generated' ? (n.presets || []).find(item => item.name === p.name) : null;
    const models = (c.models || []).map(item => generated && item.label === generated.model
      ? [item.value, generated.label, item.label] : [item.value, item.label, item.hint || item.value]);
    const current = c.model || '';
    if (current && !models.some(item => item[0] === current)) models.unshift([current, current.split(':').pop(), 'policy.py 里没有这个类']);
    if (c.trained)
      for (const item of n.presets || [])
        if (!generated || item.name !== generated.name) models.push([`preset:${item.name}`, item.label, item.description]);
    let rows = `<div class="rl-field"><span class="rl-lbl">网络</span>${dd(models, current,
      value => value.startsWith('preset:') ? applyPreset(value.slice(7)) : act('outliner/component', {role: c.role, field: 'model', value}),
      {placeholder: '选择…', disabled: !models.length})}
      ${current.startsWith('.policy:') ? codeLink('policy.py', current.split(':')[1], '') : ''}
      <button class="rl-icon sm" data-model-new="${esc(c.role)}" title="新建网络类">${I.plus}</button></div>`;
    if (!c.trained)
      return `<div class="rl-comp rl-model">${head}${rows}</div>`;
    const hidden = (t.hidden_dims || []).join(', ');
    // 高级: the network's size and the generated network's own constants; their defaults work.
    let advanced = `<div class="rl-field"><span class="rl-lbl" title="每层的宽度（train.yaml actor.model.hidden_dims）">隐藏层</span>
      <input data-network="hidden_dims" value="${esc(hidden)}" placeholder="256, 128" spellcheck="false"></div>`;
    for (const field of (generated || {}).parameters || []) {
      const value = p.parameters && p.parameters[field.name] !== undefined ? p.parameters[field.name] : field.default;
      advanced += `<div class="rl-field"><span class="rl-lbl">${esc(field.label)}</span>${nf(`preset:${field.name}`, value,
        {step: .01, digits: 3, unit: field.unit || ''})}</div>`;
    }
    if (advanced)
      rows += `<div class="rl-field"><span class="rl-lbl"></span><button class="rl-link" data-advanced>${advancedOpen ? '收起高级' : '高级…'}</button></div>` + (advancedOpen ? advanced : '');
    return `<div class="rl-comp rl-model">${head}${rows}</div>`;
  }
  let advancedOpen = false;
  // + in the network row: a name and one of the templates policy.py can take, then the layer uses it. A name the
  // file already has is reused (nothing is appended twice), and the same class serves any number of layers.
  function newModelDialog(role) {
    const scene = inspector.scene || {}, layers = scene.components || [];
    const index = layers.findIndex(layer => layer.role === role), layer = layers[index] || {};
    const next = layers[index + 1];
    const known = new Set((scene.models || []).map(item => item.value.split(':').pop()));
    let name = `${role.charAt(0).toUpperCase()}${role.slice(1).replace(/[^A-Za-z0-9]/g, '')}Net`;
    while (known.has(name)) name += '_';
    // What gets written follows from the layer: the trained one outputs actions, a fixed one hands on a dict.
    const what = layer.trained
      ? '全连接网络：全部输入展平后接多层感知机，输出动作；层宽取下面的“隐藏层”。'
      : '把这一层读到的量原样交给下一层（返回字典），之后改成你的计算。';
    const parts = next ? ((layer.returns || {}).parts || []) : [];
    const keep = parts.length ? `<p class="rl-hint">${esc(roleName(next.role))} 现在读 ${esc(role)} 的
      <b>${parts.map(esc).join('、')}</b>：新类要返回同样的名字，否则也要改 ${esc(roleName(next.role))}（编辑器和 check 会指出）。</p>` : '';
    dialog('新建网络', `<p>在 policy.py 末尾加一个类，并让 <b>${esc(roleName(role))}</b> 用它：${what}</p>
      <div class="rl-field"><span class="rl-lbl">类名</span><input id="rl-model-name" value="${esc(name)}" spellcheck="false"></div>
      <p class="rl-hint">和已有的类同名时直接用那个类，不会重复写。</p>${keep}`,
    [['取消', '', closeDialog], ['新建', '', box => {
      const input = box.querySelector('#rl-model-name');
      act('outliner/policy_model_new', {role, name: input ? input.value.trim() : name}).then(() => closeDialog());
    }]]);
  }
  // Choosing a preset writes policy.py; a hand-edited or hand-written file is only replaced after confirming.
  async function applyPreset(name) {
    const n = (inspector.scene || {}).network || {}, state = n.state;
    if (state !== 'edited' && state !== 'handwritten') return act('outliner/policy_preset', {name});
    dialog('覆盖 policy.py', `<p>policy.py ${state === 'edited' ? '是由预设生成后手改的' : '是自己写的'}，用预设重新生成会<b>替换现有内容</b>。</p>
      <p class="rl-hint">覆盖先写进草稿，原文件另存为 policy.py.bak；保存前可“放弃修改”，保存后也能在 代码 → 版本 里取回。</p>`, [
      ['取消', '', closeDialog], ['覆盖', 'danger', () => { closeDialog(); act('outliner/policy_preset', {name, force: true}); }]]);
  }
  // The subject picker: the scene's things as the tree lists them, a robot's frames (its tcp: where an arm works) and
  // joints folded under it -- open from the start for a robot fixed to its base, whose base never moves.
  function openSubject(button) {
    const k = (inspector.scene || {}).task || {}, index = +button.dataset.subject, groups = k.groups || [];
    const subject = ((k.conditions || [])[index] || {}).subject || {};
    const pop = $('rl-pop'), rect = button.getBoundingClientRect(), widened = new Set();
    for (const group of groups)
      if (group.fixed || [...(group.points || []), ...(group.joints || [])].some(child => child.key === subject.value)) widened.add(group.key);
    const search = groups.length > 8;
    const draw = words => {
      const hit = (text, key) => !words || `${text} ${key}`.toLowerCase().includes(words);
      const html = [];
      for (const group of groups) {
        const joints = [...(group.points || []).map(point => ({...point, point: true})), ...(group.joints || [])];
        const open = widened.has(group.key) || (words && joints.some(j => hit(j.label, j.key)));
        const shown = joints.filter(joint => hit(joint.label, joint.key));
        if (!hit(group.label, group.key) && !shown.length) continue;
        html.push(`<div class="rl-srow${group.key === subject.value ? ' on' : ''}" data-key="${esc(group.key)}"${group.fixed ? ' title="底座固定：它本身不会移动，选下面的末端（tcp）"' : ''}>
          ${joints.length ? `<span class="caret${open ? ' open' : ''}" data-fold="${esc(group.key)}">${I.caret}</span>` : '<span class="caret none"></span>'}
          <span class="ico">${svg(ICON[group.icon] || ICON.box)}</span><span class="nm">${esc(group.label)}</span></div>`);
        if (open)
          html.push(...shown.map(joint => `<div class="rl-srow sub${joint.key === subject.value ? ' on' : ''}" data-key="${esc(joint.key)}">
            <span class="caret none"></span><span class="ico">${joint.point ? I.target : svg(joint.prismatic ? ICON.slide : ICON.joint)}</span>
            <span class="nm">${esc(joint.label)}</span></div>`));
      }
      return html.join('') || '<div class="none">没有匹配项</div>';
    };
    const list = () => pop.querySelector('.rl-stree');
    pop.innerHTML = (search ? `<label class="find">${I.search}<input placeholder="搜索"></label>` : '') + `<div class="rl-stree">${draw('')}</div>`;
    pop.hidden = false;
    pop.style.minWidth = Math.min(rect.width, 320) + 'px';  // a whole-row button does not widen the list
    const below = innerHeight - rect.bottom - 8, height = Math.min(pop.scrollHeight, 340);
    pop.style.left = Math.min(rect.left, innerWidth - pop.offsetWidth - 8) + 'px';
    pop.style.top = (below >= height || below > rect.top ? rect.bottom + 4 : rect.top - height - 4) + 'px';
    const input = pop.querySelector('input'), words = () => (input ? input.value.trim().toLowerCase() : '');
    pop.onclick = event => {
      const fold = event.target.closest('[data-fold]');
      if (fold) {  // a caret: show or hide this entity's joints, without choosing anything
        widened.has(fold.dataset.fold) ? widened.delete(fold.dataset.fold) : widened.add(fold.dataset.fold);
        list().innerHTML = draw(words());
        return;
      }
      const row = event.target.closest('[data-key]');
      if (!row) return;
      pop.hidden = true; button.focus();
      if (row.dataset.key !== subject.value) editTask({index, subject: row.dataset.key});
    };
    pop.onkeydown = event => {
      if (event.key === 'Escape') { event.preventDefault(); pop.hidden = true; button.focus(); }
      if (event.key === 'Enter' && words()) {  // the first thing matching what was typed
        const first = pop.querySelector('.rl-srow.sub[data-key]') || pop.querySelector('.rl-srow[data-key]');
        if (first) { pop.hidden = true; editTask({index, subject: first.dataset.key}); }
      }
    };
    if (input) { input.oninput = () => { list().innerHTML = draw(words()); }; input.focus(); }
  }
  // An edit of the task card: task.py is written once every condition is complete; one written or changed by hand is
  // only replaced after confirming.
  async function editTask(request) {
    const body = {op: 'edit', ...request};
    const r = await act('outliner/task', body);
    if (!r || r.written !== false || r.state !== 'readonly') return r;
    dialog('覆盖 task.py', '<p>task.py 会被<b>替换</b>（先写进草稿，原文件另存为 task.py.bak）。保存前可“放弃修改”，保存后也能在 代码 → 版本 里取回。</p>', [
      ['取消', '', closeDialog], ['覆盖', 'danger', () => { closeDialog(); act('outliner/task', {...body, force: true}); }]]);
    return r;
  }
  const saveInputs = () => { if (store) { store.setItem('rl.inputs', JSON.stringify([...inputsOpen])); store.setItem(addedKey(), JSON.stringify([...inputsAdded])); } };
  const withFrames = (shape, frames) => shape ? shape.replace(/^B×/, `B×${frames}×`) : `B×${frames}×…`;
  // A quantity outside the scene's entities, named for what it is to this component.
  function extraLabel(q, role) {
    const label = String(q.label || q.name).replace(/（.*）/, '');
    if (q.group === 'simulation') return label;
    if (q.group === role) return q.name === 'output' ? '上一步的动作' : label;
    return `${roleName(q.group)} ${label}`;
  }
  function entitySections(d) {
    const out = [];
    let transform = vec3('位置', 'pos', d.position, {step: .01, digits: 4, off: d.locked}) + vec3('旋转', 'rot', d.rotation, {step: 1, digits: 2, off: d.locked});
    if (d.scale) transform += vec3('缩放', 'scale', d.scale, {step: .01, digits: 3});
    // an object that moves: the mass it has (the asset's, which a scale keeps, unless the scene sets one)
    if (d.mass) {
      const own = d.mass.value != null, kg = d.mass.authored != null ? `${+d.mass.authored.toPrecision(3)} kg` : '';
      transform += `<div class="rl-field rl-mass"><span class="rl-lbl">质量</span>${nf('mass', own ? d.mass.value : d.mass.authored, {step: .01, digits: 3, unit: 'kg'})}
        ${own ? `<button class="rl-icon sm" data-act="mass_asset" title="${kg ? `用资产写的质量（${kg}）` : '去掉，用资产的质量'}">${I.x}</button>`
              : `<span class="rl-note" title="资产文件写的质量；缩放不改变它，输入数值改为场景自己的质量">资产</span>`}</div>`;
    }
    if (d.kind === 'entity') transform += parentLines(d);
    out.push(['transform', '变换', transform]);
    if (d.map) out.push(['map', '地图', `<div class="rl-field"><span class="rl-lbl">显示</span><div class="rl-seg">${d.map.choices.map(([k, l]) =>
      `<button data-map="${k}" class="${k === d.map.display ? 'on' : ''}">${l}</button>`).join('')}</div></div>
      <div class="rl-field"><span class="rl-lbl">碰撞</span><span class="rl-note">${esc(d.map.collision)}</span></div>`]);
    if (d.camera) out.push(['view', '画面', `<div class="rl-cam" style="aspect-ratio:${d.camera.width} / ${d.camera.height}" title="编辑器示意渲染：位姿与内参同 scene.yaml，不是仿真传感器图像">
      <img id="rl-cam" alt="">${d.camera.error ? `<span class="err">${esc(d.camera.error)}</span>` : ''}<button class="rl-icon" data-act="camera" title="重新渲染">${I.rotate}</button></div>
      <button class="rl-btn wide" data-act="camera_view" title="相机移到当前 3D 视图的位置并朝同一方向看；装在连杆上的相机保持安装，记录相对连杆的位姿">${I.focus}<span>对准当前视角</span></button>`]);
    const params = (d.parameters || []).map(paramField).join('') + (d.parameters_json !== undefined ? `<textarea class="rl-text" data-json rows="5">${esc(d.parameters_json)}</textarea>` : '');
    // A sensor's or a light's parameters are what it is; a robot's or an object's are tuning, folded away.
    if (params) out.push(['sensor', 'light'].includes(d.category) ? ['params', '参数', params] : ['advanced', '高级', params]);
    const roles = (d.roles || []).filter(role => (d.signals || []).some(q => role in q.roles));
    if (roles.length) out.push(['observe', '观察', `<div class="rl-obs" style="grid-template-columns:1fr ${roles.map(() => '24px').join(' ')}"><span></span>
      ${roles.map(r => `<span class="h" style="color:${roleVar(r)}" title="${esc(roleName(r))}${d.train === r ? '（训练中）' : ''}">${esc(roleMark(r))}</span>`).join('')}
      ${d.signals.map(q => `<span class="q" title="obs.${esc(q.key)} · ${esc([q.shape, q.unit].filter(Boolean).join(' '))}">${esc(short(q.label || q.name))}</span>` + roles.map(r => {
        const on = q.roles[r]; return `<span class="rl-tick${on ? ' on' : ''}${on === null || on === undefined ? ' na' : ''}" style="${on ? `background:${roleVar(r)}` : ''}" data-role="${r}" data-key="${esc(q.key)}" data-on="${on ? 1 : 0}"></span>`;
      }).join('')).join('')}</div>`]);
    if (d.mode || (d.joints && d.joints.length)) {
      // An imported asset with joints: a robot the policy drives, or a passive object (a drawer, a lid).
      let body = d.robot !== undefined ? `<div class="rl-line" title="打开后它的关节由策略控制（像机械臂、机器狗）；关闭则是被动的物体（像抽屉、门）">
          <span class="grow">作为机器人</span><span class="rl-toggle${d.robot ? ' on' : ''}" data-robot></span></div>` : '';
      body += d.gravity !== undefined ? `<div class="rl-line" title="打开后它的连杆不受重力（gravity_compensation），关节只管跟踪目标，像真机械臂控制器自带的重力补偿；动作是“当前位置 + 增量”时不会慢慢下垂">
          <span class="grow">重力补偿</span><span class="rl-toggle${d.gravity ? ' on' : ''}" data-gravity></span></div>` : '';
      body += d.mode ? `<div class="rl-seg">${MODES.filter(([m]) => d.automatic || m === d.mode).map(([m, label]) =>
          `<button data-mode="${m}" class="${d.mode === m ? 'on' : ''}">${label}</button>`).join('')}</div>` : '';
      body += (d.joints || []).map(j => {
        const lim = j.limits && j.limits.length === 2 && isFinite(j.limits[0]) && isFinite(j.limits[1]) && j.limits[0] < j.limits[1] ? j.limits : null;
        const t = lim && typeof j.value === 'number' ? Math.max(0, Math.min(1, (j.value - lim[0]) / (lim[1] - lim[0]))) : null;
        return `<div class="rl-joint${d.selected_joint === j.name ? ' on' : ''}" data-joint="${esc(j.name)}" title="${esc(j.name)} → ${esc(j.link)}${j.index === null ? '' : ` · 动作目标第 ${j.index + 1} 列`}">
          <span class="nm"><span>${esc(j.name)}</span>${d.couplable ? `<button class="rl-couple${j.follows ? ' on' : ''}" data-couple="${esc(j.name)}"
            title="${j.follows ? `跟随 ${esc(j.follows.leader)}：本关节 = ${j.follows.ratio} × 主动关节${j.follows.offset ? ` + ${j.follows.offset}` : ''}（点击修改）` : '联动：让它按比例跟随另一个关节（如踏板带动盖子）'}">${I.link}${j.follows ? `<em>×${+(+j.follows.ratio).toFixed(3)}</em>` : ''}</button>` : ''}</span>
          <div class="rl-track${lim ? '' : ' none'}" data-track="${esc(j.name)}" data-lo="${lim ? lim[0] : ''}" data-hi="${lim ? lim[1] : ''}">
            ${t === null ? '' : `<div class="fill" style="left:0;width:${t * 100}%"></div><div class="knob" style="left:${t * 100}%"></div>`}</div>
          ${nf(`joint:${j.name}`, j.value, {step: j.type === 'prismatic' ? .001 : .01, digits: 3})}</div>`;
      }).join('');
      out.push(['control', d.mode ? '控制' : '关节', body]);
    }
    if (d.shape) out.push(['shape', '形状', `<div class="rl-seg">${[['point', '点'], ['direction', '方向'], ['rectangle', '矩形'], ['box', '长方体']].map(([k, label]) =>
        `<button data-shape="${k}" class="${d.shape.shape === k ? 'on' : ''}">${label}</button>`).join('')}</div>` +
      (d.shape.size.length ? `<div class="rl-row3"><span>尺寸</span>${d.shape.size.map((v, i) => nf(`size:${i}`, v, {step: .01, digits: 3, axis: 'xyz'[i]})).join('')}</div>` : '')]);
    if (d.reset) out.push(['reset', '生成位置', resetBody(d.reset)]);
    if (d.motion && !d.motion.blocked) out.push(['motion', '运动', motionBody(d.motion)]);
    return out;
  }
  // The parent: which entity, how (mounted / followed / fixed, or only laid out with it) and at which link.
  function parentLines(d) {
    const pick = `<button class="rl-icon sm${ui && ui.picking ? ' on' : ''}" data-act="pick" title="在视图或场景树中点选父物体（点到机器人的哪个连杆就装在哪个连杆上）P">${I.target}</button>`;
    if (!d.parent) {
      const targets = d.targets.map(t => [t.path, t.label, t.path]);
      return `<div class="rl-field"><span class="rl-lbl">父物体</span>${dd(targets, null, target => parentDialog({target}), {placeholder: '无', search: true})}${pick}</div>`;
    }
    const p = d.parent, relation = (p.modes || []).find(([m]) => m === p.mode);
    const link = p.body && p.body.startsWith('.*') ? `所有 *${p.body.slice(2).replace(/\\/g, '')}` : p.body;
    const where = [relation ? relation[1] : '', link ? `在 ${link}` : ''].filter(Boolean).join(' · ');
    return `<div class="rl-field"><span class="rl-lbl">父物体</span><span class="rl-chip grow" data-act="reparent" title="改关系、连杆或位置">${I.link}<span>${esc(baseName(p.entity))}</span>
      <em>${esc(where)}</em><span class="x" data-act="unparent" title="解除（Alt+P）">${I.x}</span></span>${pick}</div>`;
  }
  // The parent dialog: how the selection hangs on ``target`` (relation, link) and where it goes (stays, or
  // moves onto the parent). Opened by a drop in the tree, a pick in the view or tree, and the panel.
  // A joint of a jointed object follows another: follower = ratio x leader + offset, held by the physics engine.
  // 增加一层 / 去掉一层: when a second layer helps, and what the editor writes (scene.yaml, a start in policy.py).
  function splitDialog() {
    const layer = ((inspector.scene || {}).components || [])[0];
    if (!layer) return;
    // What the new layer reads: one of the policy's scene inputs, a target (an abstract entity) first.
    const groups = layer.inputs.filter(g => g.path && g.read).sort((a, b) => b.abstract - a.abstract);
    const sources = groups.flatMap(g => g.rows.filter(q => q.enabled).map(q => [q.key, `${g.label} · ${short(q.label || q.name).replace(/（.*）/, '')}`]));
    if (!sources.length) return toast(`${layer.role} 还没有读场景里的东西；先给它选一项输入`, true);
    let source = sources[0][0];
    dialog('增加一层', `
      <p>在 ${esc(layer.role)} 前面加一层<b>上层规划</b>：它不直接控制机器人，只把结果（目标点、路径、指令）交给 ${esc(layer.role)}；
        可以跑得更慢，也可以是现成的模型或手写规则。</p>
      <div class="rl-field rl-newlayer"><span class="rl-lbl">名称</span><input id="rl-split-name" value="plan" spellcheck="false">
        <span class="rl-lbl">每</span><input id="rl-split-period" value="${(+layer.period * 10).toFixed(3).replace(/\.?0+$/, '')}"><em class="rl-unit">s</em></div>
      <div class="rl-field"><span class="rl-lbl">读取</span><span id="rl-split-source"></span></div>
      <p class="rl-hint">policy.py 末尾会加上它的起始代码（先原样转交所选的量），改成你的计算。</p>`, [
      ['取消', '', closeDialog],
      ['增加', 'primary', box => { const name = box.querySelector('#rl-split-name').value.trim(), period = +box.querySelector('#rl-split-period').value;
        closeDialog(); act('ui/split_policy', {name, period, source}); }]], () => {
        const slot = () => { $('rl-split-source').innerHTML = dd(sources, source, v => { source = v; slot(); }, {scope: 'g'}); };
        slot(); });
  }
  function mergeDialog() {
    const layers = ((inspector.scene || {}).components || []);
    if (layers.length !== 2) return;
    const [first, second] = layers;
    dialog(`去掉 ${first.role}`, `<p>去掉 <b>${esc(first.role)}</b>，只留 <b>${esc(second.role)}</b>（它读的其他输入不变）。</p>
      <p class="rl-hint">policy.py 里 ${esc(first.role)} 的代码保留；${esc(second.role)} 如果用到 obs.${esc(first.role)}，需要改掉。可用 Ctrl-Z 撤回。</p>`, [
      ['取消', '', closeDialog], ['去掉', 'danger', () => { closeDialog(); act('ui/merge_policy', {}); }]]);
  }
  function couplingDialog(name) {
    const d = inspector, joint = d.joints.find(j => j.name === name), others = d.joints.filter(j => j.name !== name);
    const choice = {leader: joint.follows ? joint.follows.leader : (others[0] || {}).name, ratio: joint.follows ? joint.follows.ratio : 1,
                    offset: joint.follows ? joint.follows.offset || 0 : 0};
    const unit = j => j && j.type === 'prismatic' ? 'm' : 'rad';
    const draw = box => {
      dropScope('g');
      const leader = d.joints.find(j => j.name === choice.leader);
      box.querySelector('.content').innerHTML = `
        <div class="rl-field"><span class="rl-lbl">跟随</span>${dd(others.map(j => [j.name, j.name]), choice.leader, value => { choice.leader = value; draw(box); }, {scope: 'g'})}</div>
        <div class="rl-field"><span class="rl-lbl">比例</span><input id="rl-cp-ratio" value="${choice.ratio}" spellcheck="false"></div>
        <div class="rl-field"><span class="rl-lbl">偏移</span><input id="rl-cp-offset" value="${choice.offset}" spellcheck="false"><em class="rl-unit">${unit(joint)}</em></div>
        <p class="rl-hint">${esc(name)} = 比例 × ${esc(choice.leader || '')} + 偏移（${unit(joint)} / ${unit(leader)}）。仿真里由物理引擎保持，力双向传递：
          推动任一个，另一个跟着动。${leader && leader.limits && joint.limits ? `例：${esc(choice.leader)} 从 ${leader.limits[0].toFixed(2)} 到 ${leader.limits[1].toFixed(2)}，
          ${esc(name)} 从 ${joint.limits[0].toFixed(2)} 到 ${joint.limits[1].toFixed(2)}，比例可取 ${((joint.limits[1] - joint.limits[0]) / (leader.limits[1] - leader.limits[0]) || 1).toFixed(3)} 或其相反数。` : ''}</p>`;
    };
    const read = box => ({ratio: +box.querySelector('#rl-cp-ratio').value, offset: +box.querySelector('#rl-cp-offset').value});
    dialog(`联动 ${name}`, '', [
      ...(joint.follows ? [['不再联动', 'danger', () => { closeDialog(); act('ui/coupling', {joint: name, leader: null}); }]] : []),
      ['取消', '', closeDialog],
      ['确定', 'primary', box => { closeDialog(); act('ui/coupling', {joint: name, leader: choice.leader, ...read(box)}); }]], draw);
  }
  async function parentDialog({target, body = null, mode = null}) {
    const d = inspector;
    if (!d.owner || d.kind !== 'entity') return;
    let options;
    try { options = await api('ui/attach?target=' + encodeURIComponent(target)); } catch (error) { toast(error.message, true); return; }
    const current = d.parent && d.parent.entity === target ? d.parent : null;
    let choice = {target, mode: mode || (current ? current.mode : options.mode), place: 'keep'};
    choice.body = body ?? (current ? current.body || '' : options.body);
    const PLACES = [['keep', '保持原位'], ['origin', '移到父物体原点'], ['align', '对齐父物体（位置与朝向）']];
    const draw = box => {
      dropScope('g');
      const links = [...(choice.mode === 'layout' || d.category === 'abstract' ? [['', '整体（根部）']] : []), ...options.groups.map(([pattern, label]) => [pattern, label]),
                     ...options.bodies.map(b => [b, b])];
      if (choice.mode !== 'layout' && !links.some(([v]) => v === choice.body)) choice.body = options.body;
      box.querySelector('.content').innerHTML = `
        <div class="rl-field"><span class="rl-lbl">父物体</span>${dd(d.targets.map(t => [t.path, t.label, t.path]), choice.target, async value => {
          closeDialog(); parentDialog({target: value}); }, {scope: 'g', search: true})}</div>
        ${options.modes.length > 1 ? `<div class="rl-field"><span class="rl-lbl">关系</span><div class="rl-seg" data-group="mode">${options.modes.map(([m, l]) =>
          `<button data-v="${m}" class="${choice.mode === m ? 'on' : ''}">${l}</button>`).join('')}</div></div>` : ''}
        ${options.linkable && links.length > 1 ? `<div class="rl-field"><span class="rl-lbl">连杆</span>${dd(links, choice.body, value => { choice.body = value; draw(box); }, {scope: 'g', search: true})}</div>` : ''}
        <div class="rl-field col"><span class="rl-lbl">位置</span><div class="rl-seg" data-group="place">${PLACES.map(([m, l]) =>
          `<button data-v="${m}" class="${choice.place === m ? 'on' : ''}">${l}</button>`).join('')}</div></div>
        <p class="rl-hint">${choice.mode === 'layout' ? '只一起摆放：移动父物体时它跟着走，仿真里没有连接。' :
          d.category === 'sensor' ? '传感器装在连杆上，随连杆运动。' : d.category === 'abstract' ? `读数跟随${choice.body ? `连杆 ${esc(choice.body)}` : '父物体根部'}，不是物理约束。` :
          '两个物体在仿真里固定连接；它自己的随机复位会去掉。'}</p>`;
    };
    dialog(`设置 ${d.label} 的父物体`, '', [['取消', '', () => { closeDialog(); act('ui/parent_choice', {}); }],
      ['确定', 'primary', async () => {
        const body = choice.mode === 'layout' || options.linkable ? choice.body : '';
        if (await act('ui/attach', {target: choice.target, body: body === undefined ? null : body, mode: choice.mode, place: choice.place})) closeDialog();
      }]], box => {
        draw(box);
        box.querySelector('.content').addEventListener('click', e => {
          const b = e.target.closest('.rl-seg[data-group] button'); if (!b) return;
          choice[b.parentElement.dataset.group] = b.dataset.v; draw(box);
        });
      });
  }
  const deg = r => Math.round(r * 1800 / Math.PI) / 10;
  // Where the entity is put each episode, as the task card asks it: fixed or random, then (random) in which area, its
  // heading fixed or random over a range, and for an abstract entity how often it is moved mid-episode. The view
  // draws the area and the range of headings (_draw_reset).
  const FULL_TURN = [-Math.PI, Math.PI];
  function resetBody(reset) {
    const seg = (attr, items, on) => `<div class="rl-seg">${items.map(([key, label, hint]) =>
      `<button data-${attr}="${key}" class="${key === on ? 'on' : ''}"${hint ? ` title="${esc(hint)}"` : ''}>${label}</button>`).join('')}</div>`;
    const random = !!reset.region;
    let body = `<div class="rl-field"><span class="rl-lbl">位置</span>${seg('rpos', [['fixed', '固定', '每回合都在现在的位置'],
      ['random', '随机', '每回合在一个区域里随机取位置']], random ? 'random' : 'fixed')}</div>`;
    if (!random) return body;
    const areas = reset.areas.map(area => [area, baseName(area)]);
    body += `<div class="rl-field"><span class="rl-lbl">区域</span>${dd([...areas, ['__new__', '新建区域…']], reset.region, value =>
      value === '__new__' ? act('ui/reset_area', {yaw: reset.yaw, interval: reset.interval})
        : act('ui/reset', {region: value, yaw: reset.yaw, interval: reset.interval}))}</div>`;
    const turning = Math.abs(reset.yaw[1] - reset.yaw[0]) > 1e-6;
    body += `<div class="rl-field"><span class="rl-lbl">朝向</span>${seg('ryaw', [['fixed', '固定', '朝向不变'],
      ['random', '随机', '绕竖直轴随机转一个角度']], turning ? 'random' : 'fixed')}</div>`;
    if (turning) body += `<div class="rl-field"><span class="rl-lbl" title="在它现在的朝向上，绕竖直轴（Z）再转这么多度；俯视逆时针为正。视图里黑色箭头是 0°，橙色扇形是范围">转动</span>
      ${nf('yaw:0', deg(reset.yaw[0]), {step: 5, digits: 1, unit: '°'})}<i class="rl-to">到</i>${nf('yaw:1', deg(reset.yaw[1]), {step: 5, digits: 1, unit: '°'})}</div>
      <div class="rl-note" style="padding: 0 0 4px 62px">0° 为现在朝向（黑箭头），绕 Z 轴转，俯视逆时针为正</div>`;
    if (reset.abstract) body += `<div class="rl-field"><span class="rl-lbl" title="回合中途每隔这么久换一个新的随机位置；0 表示只在回合开始时随机">换位</span>
      ${nf('interval', reset.interval || 0, {step: .5, digits: 2, unit: 's'})}<span class="rl-note">${reset.interval ? '回合中途也换' : '只在回合开始'}</span></div>`;
    return body;
  }
  function motionBody(motion) {
    const m = motion.draft || {}, kind = m.type || '';
    let body = `<div class="rl-seg">${[['', '无'], ['wander', '游走'], ['path', '路径'], ['custom', '自定义']].map(([k, label]) =>
      `<button data-motion="${k}" class="${kind === k ? 'on' : ''}">${label}</button>`).join('')}</div>`;
    const speed = Array.isArray(m.speed) ? m.speed : [m.speed ?? .1, m.speed ?? .1];
    if (kind === 'wander' || kind === 'path') body += `<div class="rl-field"><span class="rl-lbl">速度</span>${nf('speed:0', speed[0], {step: .01, digits: 3, unit: 'm/s'})}${nf('speed:1', speed[1], {step: .01, digits: 3, unit: 'm/s'})}</div>
      <div class="rl-line"><span class="grow">朝向运动方向</span><span class="rl-toggle${m.face ? ' on' : ''}" data-mtoggle="face"></span></div>`;
    if (kind === 'wander') {
      const options = [...(motion.own_region ? [['', '复位区域']] : []), ...motion.areas.map(a => [a, baseName(a)])];
      body += `<div class="rl-field"><span class="rl-lbl">区域</span>${dd(options, m.region || '', region => {
        const next = {...inspector.motion.draft}; if (region) next.region = region; else delete next.region; act('ui/motion', {motion: next}); }, {placeholder: '选择区域'})}</div>`;
    }
    if (kind === 'path') body += `<div class="rl-line" style="gap:6px"><span class="grow">${(m.points || []).length} 个点</span>
        <button class="rl-btn" data-point="add">在视图中点选</button><button class="rl-btn" data-point="pop">撤一个</button></div>
      <div class="rl-line"><span class="grow">循环</span><span class="rl-toggle${m.loop !== false ? ' on' : ''}" data-mtoggle="loop"></span></div>
      <div class="rl-line"><span class="grow">复位到路径上随机位置</span><span class="rl-toggle${m.start === 'random' ? ' on' : ''}" data-mtoggle="start"></span></div>`;
    if (kind === 'custom') body += `<div class="rl-field"><span class="rl-lbl">函数</span><input data-function value="${esc(m.function || '.behaviors:step')}"></div>`;
    if (kind === 'wander' || kind === 'path') body += `<div class="rl-line"><button class="rl-btn" data-act="preview">▶ 预览</button></div>`;
    return body;
  }
  function paramField(f) {
    const v = f.value, [name, unit, whole] = splitLabel(f.label);
    const label = `<span class="rl-lbl" title="${esc(whole)} · ${esc(f.name)}">${esc(name)}</span>`;
    if (f.type === 'boolean' && typeof v === 'boolean')
      return `<div class="rl-line"><span class="grow" title="${esc(whole)}">${esc(name)}</span><span class="rl-toggle${v ? ' on' : ''}" data-param-toggle="${esc(f.name)}"></span></div>`;
    if (f.type === 'choice' && (f.options || []).includes(v))
      return `<div class="rl-field">${label}${dd(f.options.map(o => [o, f.option_labels[o] || o]), v, value => act('ui/parameter', {name: f.name, value}))}</div>`;
    if (f.type === 'choices' && Array.isArray(v))
      return `<div class="rl-field col">${label}<div class="rl-options">${(f.options || []).map(o => `<button class="${v.includes(o) ? 'on' : ''}" data-choice="${esc(f.name)}" data-opt="${esc(o)}"
        title="${esc(o)}"><span class="rl-check">${I.check}</span>${esc(f.option_labels[o] || o)}</button>`).join('')}</div></div>`;
    if (f.bodies && f.bodies.length)
      return `<div class="rl-field">${label}${dd(f.bodies.map(b => [b, b]), v, value => act('ui/parameter', {name: f.name, value}), {placeholder: '选择连杆'})}</div>`;
    if ((f.type === 'integer' || f.type === 'number') && typeof v === 'number')
      return `<div class="rl-field">${label}${nf(`param:${f.name}`, v, {step: f.type === 'integer' ? 1 : .01, digits: f.type === 'integer' ? 0 : 3, unit})}</div>`;
    if (f.type === 'vector' && Array.isArray(v))
      return `<div class="rl-field">${label}${v.map((x, i) => nf(`param:${f.name}:${i}`, x, {step: .01, digits: 3, unit})).join('')}</div>`;
    if (f.type === 'text' && typeof v === 'string')
      return `<div class="rl-field">${label}<input data-param="${esc(f.name)}" value="${esc(v)}"></div>`;
    // A table of numbers per name (gains per joint): one row each, numbers editable like the others.
    const numeric = x => typeof x === 'number' || (Array.isArray(x) && x.length && x.every(n => typeof n === 'number'));
    if (v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length && Object.values(v).every(numeric))
      return `<div class="rl-sub" title="${esc(f.name)}">${esc(name)}</div>` + Object.entries(v).map(([k, x]) =>
        `<div class="rl-field"><span class="rl-lbl" title="${esc(k)}">${esc(KEY_LABELS[k] || k)}</span>${[].concat(x).map((n, i) =>
          nf(`pdict:${f.name}:${k}:${i}`, n, {step: Math.abs(n) >= 10 ? 1 : .05, digits: 3, unit})).join('')}</div>`).join('');
    if (v === null || v === undefined)
      return `<div class="rl-field">${label}<input data-param-json="${esc(f.name)}" placeholder="资产默认"></div>`;
    return `<div class="rl-field col">${label}<textarea class="rl-text" data-param-json="${esc(f.name)}" rows="2">${esc(JSON.stringify(v))}</textarea></div>`;
  }
  let rightTab = (store && store.getItem('rl.tab')) || 'object';
  const showTab = tab => { rightTab = tab; if (store) store.setItem('rl.tab', tab); renderInspector(); };
  function renderInspector() {
    const box = $('rl-right'), d = inspector;
    if (interacting || !$('rl-pop').hidden || (box.contains(document.activeElement) && document.activeElement.matches('input, textarea'))) {
      renderInspector.pending = true;  // drawn once the pointer, the list or the typing is done
      return;
    }
    renderInspector.pending = false;
    dropScope('i');
    let head, list;
    if (!d.scene) { box.innerHTML = ''; return; }
    // Two tabs: the task and policy, and the selection. The one picked stays when the selection changes, so the policy
    // can be edited while objects are clicked in the view; with nothing selected only the policy is there to show.
    const scene = !d.owner || rightTab === 'scene';
    const tabs = `<div id="rl-tabs"><button data-tab="scene" class="${scene ? 'on' : ''}">${I.scene}<span>任务 · 策略</span></button>
      <button data-tab="object" class="${scene ? '' : 'on'}"${d.owner ? '' : ' disabled'}>${svg(ICON[d.icon] || ICON.box)}<span>${esc(d.owner ? d.label : '对象')}</span></button></div>`;
    if (scene) {
      head = tabs;
      list = sceneSections(d.scene);
    } else {
      head = tabs + `<div id="rl-head"><span class="ico">${svg(ICON[d.icon] || ICON.box)}</span><input id="rl-name" value="${esc(d.label)}"${d.kind === 'entity' ? '' : ' disabled'}>
        <button class="rl-icon" data-act="focus" title="聚焦 F">${I.focus}</button>
        ${d.kind === 'entity' ? `<button class="rl-icon" data-act="delete" title="删除">${I.trash}</button>` : ''}</div>`;
      list = entitySections(d);
    }
    for (const [key] of list) if (!order.includes(key)) {  // a section seen for the first time: at its usual place
      const later = order.findIndex(k => SECTIONS.indexOf(k) > SECTIONS.indexOf(key));
      order.splice(later < 0 ? order.length : later, 0, key);
    }
    list.sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0]));
    const scroll = box.scrollTop;
    box.innerHTML = head + list.map(([key, title, body]) => `<section class="rl-sec${folded.has(key) ? ' folded' : ''}${flashed.key === key && Date.now() < flashed.until ? ' flash' : ''}" data-sec="${key}">
      <h4 draggable="true">${title}<span class="chev">${I.chev}</span></h4><div class="body">${body}</div></section>`).join('');
    box.scrollTop = scroll;
    shownCamera = null; showCamera();
  }
  const right = $('rl-right');
  right.addEventListener('click', event => {
    const t = event.target, d = inspector;
    const head = t.closest('.rl-sec > h4');
    // each section opens and folds on its own; several can be open at once
    if (head) { const key = head.parentElement.dataset.sec; folded.has(key) ? folded.delete(key) : folded.add(key); saveSections(); renderInspector(); return; }
    const tab = t.closest('[data-tab]');
    if (tab) return tab.disabled ? undefined : showTab(tab.dataset.tab);
    const a = t.closest('[data-act]')?.dataset.act;
    if (a === 'focus') return act('ui/focus', {});
    if (a === 'delete') return confirmDelete();
    if (a === 'unparent') return act('ui/parent', {target: null});
    if (a === 'reparent') return parentDialog({target: d.parent.entity, body: d.parent.body || '', mode: d.parent.mode});
    if (a === 'preview') return act('ui/motion_preview', {});
    if (a === 'pick') return setPicking(!(ui && ui.picking));
    if (a === 'camera') return act('ui/camera', {});
    if (a === 'camera_view') return act('ui/camera_view', {});
    if (a === 'add_model') return act('ui/add_model', {});
    if (a === 'mass_asset') return act('ui/parameter', {name: 'mass', value: null});
    const rpos = t.closest('[data-rpos]'), ryaw = t.closest('[data-ryaw]');
    if (rpos && d.reset) {
      if (rpos.dataset.rpos === 'fixed') return act('ui/reset', {region: null});
      if (d.reset.region) return;
      return d.reset.areas.length ? act('ui/reset', {region: d.reset.areas[0], yaw: d.reset.yaw, interval: d.reset.interval})
        : act('ui/reset_area', {yaw: d.reset.yaw, interval: d.reset.interval});
    }
    if (ryaw && d.reset && d.reset.region)
      return act('ui/reset', {region: d.reset.region, yaw: ryaw.dataset.ryaw === 'random' ? FULL_TURN : [0, 0], interval: d.reset.interval});
    const mapMode = t.closest('[data-map]');
    if (mapMode) return act('ui/map_display', {mode: mapMode.dataset.map});
    if (a === 'split_policy') return splitDialog();
    if (t.closest('[data-advanced]')) { advancedOpen = !advancedOpen; return renderInspector(); }
    const pickSubject = t.closest('[data-subject]');
    if (pickSubject && $('rl-pop').hidden) return openSubject(pickSubject);
    const taskNew = t.closest('[data-task-new]');
    if (taskNew) { const [index, slot] = taskNew.dataset.taskNew.split(':'); return act('outliner/task_entity', {index: +index, slot}); }
    if (t.closest('[data-task-add]')) return editTask({op: 'add'});
    if (t.closest('[data-task-replace]')) {
      return dialog('用任务卡重写', '<p>设置好任务后，task.py 会被<b>替换</b>（先写进草稿，原文件另存为 task.py.bak）。保存前可“放弃修改”，保存后也能在 代码 → 版本 里取回。</p>', [
        ['取消', '', closeDialog], ['重写', 'danger', () => { closeDialog(); editTask({op: 'start'}); }]]);
    }
    const taskLink = t.closest('[data-tlink]');
    if (taskLink) {
      const [index, value] = taskLink.dataset.tlink.split(':');
      return editTask({op: 'link', index: +index, value});
    }
    const rewardRemove = t.closest('[data-reward-remove]');
    if (rewardRemove) {
      const key = rewardRemove.dataset.rewardRemove;
      return editTask({op: 'reward', remove: /^\d+$/.test(key) ? +key : key});
    }
    const rewardShape = t.closest('[data-reward-shape]');
    if (rewardShape && !rewardShape.classList.contains('on')) {
      const [index, key] = rewardShape.dataset.rewardShape.split(':');
      return editTask({op: 'reward', index: +index, shape: key});
    }
    const taskMode = t.closest('[data-task-mode]');
    if (taskMode && !taskMode.classList.contains('on')) return editTask({op: 'task', parameters: {mode: taskMode.dataset.taskMode}});
    const taskRemove = t.closest('[data-task-remove]');
    if (taskRemove) return editTask({op: 'remove', index: +taskRemove.dataset.taskRemove});
    const newModel = t.closest('[data-model-new]');
    if (newModel) return newModelDialog(newModel.dataset.modelNew);
    if (a === 'merge_policy') return mergeDialog();
    const couple = t.closest('[data-couple]'); if (couple) return couplingDialog(couple.dataset.couple);
    const path = t.closest('[data-path]'); if (path && path.dataset.path) {
      if (path.dataset.show !== undefined) showTab('object');  // its properties, not only the selection
      return act('outliner/select', {id: 'entity:' + path.dataset.path});
    }
    const drop = t.closest('[data-drop]'); if (drop) {
      const [role, key] = drop.dataset.drop.split('|');
      const g = ((d.scene || {}).components || []).find(c => c.role === role)?.inputs.find(x => x.key === key);
      inputsAdded.delete(drop.dataset.drop); inputsOpen.delete(drop.dataset.drop); saveInputs();
      const keys = (g ? g.rows : []).filter(q => q.enabled).map(q => q.key);
      return keys.length ? act('ui/unread', {role, keys}) : renderInspector();
    }
    const group = t.closest('[data-group]'); if (group) {
      const id = group.dataset.group; inputsOpen.has(id) ? inputsOpen.delete(id) : inputsOpen.add(id); saveInputs(); return renderInspector();
    }
    const train = t.closest('[data-train]'); if (train && !train.classList.contains('on')) return act('outliner/train', {role: train.dataset.train});
    const reads = t.closest('[data-reads]'); if (reads) return act('outliner/lens', reading() === reads.dataset.reads ? {lens: 'scene'} : {lens: 'observe', role: reads.dataset.reads});
    const extra = t.closest('[data-extra]'); if (extra && !t.closest('.rl-nf')) return act('outliner/observe', {role: extra.dataset.role, key: extra.dataset.extra, on: extra.dataset.on !== '1'});
    const mode = t.closest('[data-mode]'); if (mode) return act('outliner/mode', {id: d.owner, mode: mode.dataset.mode});
    const tick = t.closest('.rl-tick[data-key]'); if (tick && !tick.classList.contains('na'))
      return act('outliner/observe', {role: tick.dataset.role, key: tick.dataset.key, on: tick.dataset.on !== '1'});
    const shape = t.closest('[data-shape]'); if (shape) return act('ui/shape', {shape: shape.dataset.shape});
    const choice = t.closest('[data-choice]'); if (choice) {
      const field = d.parameters.find(f => f.name === choice.dataset.choice), o = choice.dataset.opt;
      const value = field.value.includes(o) ? field.value.filter(x => x !== o) : [...field.value, o];
      if (!value.length) return toast('至少保留一项', true);
      return act('ui/parameter', {name: field.name, value});
    }
    const motion = t.closest('[data-motion]'); if (motion) {
      const kind = motion.dataset.motion;
      return act('ui/motion', {motion: !kind ? null : kind === 'custom' ? {type: 'custom', function: '.behaviors:step'} : {type: kind, speed: .1}}); }
    const mt = t.closest('[data-mtoggle]'); if (mt) { const m = {...d.motion.draft}, k = mt.dataset.mtoggle;
      if (k === 'face') { if (m.face) delete m.face; else m.face = true; }
      if (k === 'loop') { if (m.loop === false) delete m.loop; else m.loop = false; }
      if (k === 'start') { if (m.start === 'random') delete m.start; else m.start = 'random'; }
      return act('ui/motion', {motion: m}); }
    const point = t.closest('[data-point]'); if (point) return act('ui/motion_point', {what: point.dataset.point});
    const toggle = t.closest('[data-param-toggle]'); if (toggle) return act('ui/parameter', {name: toggle.dataset.paramToggle, value: !toggle.classList.contains('on')});
    const robot = t.closest('[data-robot]'); if (robot) return act('ui/robot', {on: !robot.classList.contains('on')});
    const gravity = t.closest('[data-gravity]'); if (gravity) return act('ui/gravity', {on: !gravity.classList.contains('on')});
    const joint = t.closest('.rl-joint'); if (joint && !t.closest('.rl-nf, .rl-track')) return act('outliner/joint', {id: d.owner, joint: joint.dataset.joint});
  });
  right.addEventListener('change', event => {
    const t = event.target, d = inspector;
    if (t.id === 'rl-name') return act('ui/label', {value: t.value});
    if (t.dataset.function !== undefined) return act('ui/motion', {motion: {...d.motion.draft, function: t.value.trim()}});
    if (t.dataset.param) return act('ui/parameter', {name: t.dataset.param, value: t.value});
    if (t.dataset.paramJson && !t.value.trim()) return;
    if (t.dataset.paramJson) { try { return act('ui/parameter', {name: t.dataset.paramJson, value: JSON.parse(t.value)}); }
      catch (error) { return toast(`${t.dataset.paramJson}：${error.message}`, true); } }
    if (t.dataset.json !== undefined) return act('ui/parameters_json', {text: t.value});
    if (t.dataset.network) return act('outliner/train_setting', {name: t.dataset.network, value: t.value});
  });
  right.addEventListener('keydown', event => { if (event.key === 'Enter' && event.target.matches('input:not(.rl-nf input)')) event.target.blur(); });
  // A joint's track: press and drag; the pose follows while dragging, the release is one undo step.
  right.addEventListener('pointerdown', event => {
    const track = event.target.closest('.rl-track[data-lo]'); if (!track || track.dataset.lo === '') return;
    event.preventDefault(); track.setPointerCapture(event.pointerId); interacting = true;
    const lo = +track.dataset.lo, hi = +track.dataset.hi, row = track.closest('.rl-joint'), field = row.querySelector('.rl-nf');
    const at = e => { const box = track.getBoundingClientRect(); const t = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
      track.querySelector('.knob').style.left = track.querySelector('.fill').style.width = `${t * 100}%`;
      const value = lo + t * (hi - lo); showField(field, value); return value; };
    commitField(`joint:${row.dataset.joint}`, at(event), false);
    const move = e => commitField(`joint:${row.dataset.joint}`, at(e), false);
    const up = e => { track.removeEventListener('pointermove', move); track.removeEventListener('pointerup', up);
      interacting = false; commitField(`joint:${row.dataset.joint}`, at(e), true); };
    track.addEventListener('pointermove', move); track.addEventListener('pointerup', up);
  });
  let dragSec = null;
  // A row dragged out of the scene tree onto the task's subject row: that thing becomes what the task is about.
  const subjectRow = event => event.target.closest?.('[data-subject-drop]');
  right.addEventListener('dragover', event => {
    const row = subjectRow(event), types = [...(event.dataTransfer?.types || [])];
    if (!row || !types.includes('text/plain')) return;
    event.preventDefault(); event.dataTransfer.dropEffect = 'link'; row.classList.add('drop');
  });
  right.addEventListener('dragleave', event => { const row = subjectRow(event); if (row) row.classList.remove('drop'); });
  right.addEventListener('drop', event => {
    const row = subjectRow(event);
    if (!row) return;
    row.classList.remove('drop');
    const data = event.dataTransfer.getData('text/plain') || '';
    if (!data.startsWith('entity:') && !data.startsWith('joint:')) return;
    event.preventDefault();
    // A scene path (world/robot) or a joint of it (world/robot#FL_hip_joint): the editor reads what it offers.
    editTask({index: +row.dataset.subjectDrop, subject: data.slice(data.indexOf(':') + 1)});
  });
  right.addEventListener('dragstart', event => { const h = event.target.closest('.rl-sec > h4'); if (h) dragSec = h.parentElement.dataset.sec; });
  right.addEventListener('dragover', event => { const s = event.target.closest('.rl-sec'); if (!dragSec || !s) return; event.preventDefault();
    right.querySelectorAll('.drag-over').forEach(e => e.classList.remove('drag-over')); s.classList.add('drag-over'); });
  right.addEventListener('drop', event => { const s = event.target.closest('.rl-sec'); if (!dragSec || !s) return; event.preventDefault();
    const target = s.dataset.sec; order.splice(order.indexOf(dragSec), 1); order.splice(order.indexOf(target), 0, dragSec);
    dragSec = null; saveSections(); renderInspector(); });
  right.addEventListener('dragend', () => { dragSec = null; right.querySelectorAll('.drag-over').forEach(e => e.classList.remove('drag-over')); });

  // ------------------------------------------------------------------ keys and polling
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') { $('rl-drawer').hidden = true; $('rl-log-panel').hidden = true; }  // dialogs, lists, menus, picks: above
    if (event.target.matches?.('input, textarea, select') || event.altKey && event.key.toLowerCase() !== 'p') return;
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && key === 'g') { event.preventDefault(); act('ui/group', {}); return; }
    if (event.ctrlKey || event.metaKey) return;
    if (event.altKey && key === 'p') { event.preventDefault(); act('ui/parent', {target: null}); }
    else if (event.key === 'A' && event.shiftKey) { event.preventDefault(); openDrawer(); }
    else if (event.key === '/') { event.preventDefault(); $('rl-filter').focus(); }
    else if (!event.shiftKey && (key === 't' || key === 'n')) toggleSide(key === 't' ? 'left' : 'right');
    else if (event.key === 'End' && inspector.owner) { event.preventDefault(); act('ui/drop', {}); }
    else if (event.key === 'F2') { event.preventDefault(); const input = $('rl-name'); if (input) { input.focus(); input.select(); } }
    else if (!event.shiftKey && key === 'p' && inspector.owner) setPicking(!(ui && ui.picking));
    else if (!event.shiftKey && {g: 'move', r: 'rotate', s: 'scale'}[key]) act('ui/gizmo', {mode: {g: 'move', r: 'rotate', s: 'scale'}[key]});
  });
  let wake = null;
  function kick() { if (wake) wake(); }
  const sleep = ms => new Promise(resolve => { const t = setTimeout(resolve, ms); wake = () => { clearTimeout(t); resolve(); }; });
  api('ui/classic', {on: false}).catch(() => {});  // viser's own panels stay hidden and are not kept up to date
  // The 3D view gets its scene over viser's websocket; the patched client marks the end of the server's replay
  // (window.__rlinfReplayDone, tools/viser_client/rlinf.patch). Opening a project, or the first native-mesh export of
  // a new scene, keeps the editor's server busy for a while (ui.exporting) and the view legitimately stays empty, so
  // judge only once it settles: then reload once per tab, and if the scene still does not come, say whether the
  // editor saw any viewer at all — 0 means the socket never arrived (VS Code's browser blocks the other port).
  // A socket the editor never saw (ui.viewers 0: VS Code's browser can drop the first connection to the other port)
  // gets no scene however long the export runs, so that case does not wait for the editor to settle.
  (async () => {
    let quiet = 0;  // consecutive seconds the editor settled without a scene in the view
    let unseen = 0;  // consecutive seconds the editor answered but had no viewer connected at all
    for (let waited = 0; waited < 180; waited += 1) {
      if (window.__rlinfReplayDone === true) { sessionStorage.removeItem('rl-view-retry'); return; }
      quiet = (ui && ui.exporting) ? 0 : quiet + 1;
      unseen = (ui && ui.viewers === 0) ? unseen + 1 : 0;
      if (quiet > (sessionStorage.getItem('rl-view-retry') ? 40 : 20) || unseen > 8) break;
      await sleep(1000);
    }
    if (window.__rlinfReplayDone === true) { sessionStorage.removeItem('rl-view-retry'); return; }
    if (!sessionStorage.getItem('rl-view-retry')) { sessionStorage.setItem('rl-view-retry', '1'); location.reload(); return; }
    if (ui && ui.viewers === 0) toast(`3D 视图没连上编辑器（编辑器没有收到任何查看器）：VS Code 内置浏览器常拦下另一个端口的连接，用 Chrome / Firefox 打开 ${location.origin}/ 即可`, true);
    else toast('3D 视图没有收到场景：刷新页面再试，或重启编辑器', true);
  })();
  setMain(mainTab);  // the tab last used (the scene unless the training page was open)
  (async function poll() {
    for (;;) {
      try {
        ui = await api('ui/state'); renderTop();
        if (ui.start && !startShown) { startShown = true; showHome(true); }
        if (codeWorkspace?.visible) { await sleep(1000); continue; }
        await loadGuide();
        await loadTree();
        const data = await api('ui/inspector' + (inspector.revision === null ? '' : `?revision=${inspector.revision}`));
        if (data.owner !== undefined) { if (!interacting) { inspector = data; renderInspector(); } } else inspector.revision = data.revision;
        if (renderInspector.pending) renderInspector();
        if (mainTab === 'train') {
          await loadTraining();
          if (!loadJobs.at || Date.now() - loadJobs.at > 2000) { loadJobs.at = Date.now(); await loadJobs(); await loadJob(); renderTraining(); }
          else if (renderTraining.pending) renderTraining();
        }
      } catch (error) { /* the editor restarts: keep what is shown */ }
      await sleep(document.hidden ? 1500 : 350);
    }
  })();
})();
