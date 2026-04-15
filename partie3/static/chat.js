/* ═══════════════════════════════════════════════════════════════
   GeoLifeCLEF 2025 — Chat WebSocket
   ═══════════════════════════════════════════════════════════════ */

// ── Session ID persistante ────────────────────────────────────────
function getSessionId() {
  let sid = localStorage.getItem('geolifeclef_session');
  if (!sid) {
    sid = 'sess_' + Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem('geolifeclef_session', sid);
  }
  return sid;
}

const SESSION_ID = getSessionId();

// ── État ──────────────────────────────────────────────────────────
let ws            = null;
let isThinking    = false;
let thinkingEl    = null;
let pendingGroup  = null;   // groupe agent en cours (thinking + tool calls + answer)

// ── Connexion WebSocket ───────────────────────────────────────────
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/chat/${SESSION_ID}`);

  ws.addEventListener('open', () => {
    setProviderLabel('Connecté', true);
  });

  ws.addEventListener('close', () => {
    setProviderLabel('Déconnecté', false);
    ws = null;
    // Reconnexion automatique après 3 s
    setTimeout(connectWS, 3000);
  });

  ws.addEventListener('error', () => {
    setProviderLabel('Erreur WS', false);
  });

  ws.addEventListener('message', e => {
    const msg = JSON.parse(e.data);
    handleServerMsg(msg);
  });
}

// ── Traitement des messages serveur ──────────────────────────────
function handleServerMsg(msg) {
  switch (msg.type) {

    case 'thinking':
      isThinking = true;
      setSendDisabled(true);
      thinkingEl = appendThinking();
      pendingGroup = null;
      break;

    case 'tool_call':
      // Supprimer l'animation de thinking si encore là
      removeThinking();
      appendToolCall(msg.name, msg.args);
      break;

    case 'answer':
      removeThinking();
      isThinking = false;
      setSendDisabled(false);
      appendAgentMessage(msg.content);
      break;

    case 'error':
      removeThinking();
      isThinking = false;
      setSendDisabled(false);
      appendErrorMessage(msg.content);
      break;

    case 'reset':
      clearMessages();
      isThinking = false;
      setSendDisabled(false);
      break;
  }
}

// ── Envoi d'un message ────────────────────────────────────────────
function sendMessage(text) {
  text = text.trim();
  if (!text || isThinking) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    appendErrorMessage('Pas de connexion au serveur. Reconnexion en cours…');
    return;
  }

  appendUserMessage(text);
  ws.send(JSON.stringify({ type: 'message', content: text }));

  const input = document.getElementById('chat-input');
  input.value = '';
  input.style.height = 'auto';
}

// ── DOM helpers ───────────────────────────────────────────────────
const messagesEl = () => document.getElementById('messages');

function scrollBottom() {
  const el = messagesEl();
  el.scrollTop = el.scrollHeight;
}

function appendUserMessage(text) {
  const div = document.createElement('div');
  div.className = 'message message-user';
  div.innerHTML = `
    <div class="message-body">
      <div class="message-content">${escapeHtml(text).replace(/\n/g, '<br>')}</div>
    </div>
  `;
  messagesEl().appendChild(div);
  scrollBottom();
}

function appendThinking() {
  const div = document.createElement('div');
  div.className = 'message message-agent';
  div.id = 'thinking-indicator';
  div.innerHTML = `
    <div class="message-avatar">🌿</div>
    <div class="message-body">
      <div class="message-sender">Assistant GeoLifeCLEF</div>
      <div class="message-content thinking-dots">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  messagesEl().appendChild(div);
  scrollBottom();
  return div;
}

function removeThinking() {
  const el = document.getElementById('thinking-indicator');
  if (el) el.remove();
  thinkingEl = null;
}

function appendToolCall(name, args) {
  // Insérer avant le thinking indicator si présent, sinon à la fin
  const thinking = document.getElementById('thinking-indicator');

  const div = document.createElement('div');
  div.className = 'tool-call-card';

  let argsStr = '';
  try {
    const entries = Object.entries(args || {});
    argsStr = entries.map(([k, v]) => {
      const val = typeof v === 'string' && v.length > 40 ? v.slice(0, 40) + '…' : String(v);
      return `<span class="tool-arg-key">${escapeHtml(k)}</span>=<span class="tool-arg-val">${escapeHtml(val)}</span>`;
    }).join(' · ');
  } catch { argsStr = ''; }

  div.innerHTML = `
    <span class="tool-icon">⚙</span>
    <span class="tool-name">${escapeHtml(name)}</span>
    ${argsStr ? `<span class="tool-args">${argsStr}</span>` : ''}
  `;

  if (thinking) {
    messagesEl().insertBefore(div, thinking);
  } else {
    messagesEl().appendChild(div);
  }
  scrollBottom();
}

function appendAgentMessage(markdown) {
  const div = document.createElement('div');
  div.className = 'message message-agent';

  const contentDiv = document.createElement('div');
  contentDiv.className = 'message-content';
  contentDiv.innerHTML = renderMarkdown(markdown);
  contentDiv.style.opacity = '0';
  contentDiv.style.transition = 'opacity 0.25s ease';

  div.innerHTML = `
    <div class="message-avatar">🌿</div>
    <div class="message-body">
      <div class="message-sender">Assistant GeoLifeCLEF</div>
    </div>
  `;
  div.querySelector('.message-body').appendChild(contentDiv);
  messagesEl().appendChild(div);
  scrollBottom();

  // Fade-in immédiat — markdown formaté visible dès le départ
  requestAnimationFrame(() => {
    contentDiv.style.opacity = '1';
    scrollBottom();
  });
}

function appendErrorMessage(text) {
  const div = document.createElement('div');
  div.className = 'message message-agent';
  div.innerHTML = `
    <div class="message-avatar">🌿</div>
    <div class="message-body">
      <div class="message-sender">Assistant GeoLifeCLEF</div>
      <div class="message-content" style="color:#ef4444">${escapeHtml(text)}</div>
    </div>
  `;
  messagesEl().appendChild(div);
  scrollBottom();
}

function clearMessages() {
  const el = messagesEl();
  // Garder uniquement le message de bienvenue
  const welcome = document.getElementById('welcome-msg');
  el.innerHTML = '';
  if (welcome) el.appendChild(welcome);
  scrollBottom();
}


// ── Markdown minimaliste ──────────────────────────────────────────
function renderMarkdown(text) {
  if (!text) return '';
  let h = escapeHtml(text);

  // Blocs code
  h = h.replace(/```[\w]*\n?([\s\S]*?)```/g, '<pre><code>$1</code></pre>');
  // Code inline
  h = h.replace(/`([^`]+)`/g, '<code style="background:#f1f5f9;padding:1px 5px;border-radius:3px;font-size:0.9em">$1</code>');
  // Gras
  h = h.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // Italique
  h = h.replace(/\*(.+?)\*/g, '<em>$1</em>');
  // Titres h3 / h2
  h = h.replace(/^### (.+)$/gm, '<h3 style="font-size:13px;font-weight:700;margin:12px 0 4px;color:#1e293b">$1</h3>');
  h = h.replace(/^## (.+)$/gm, '<h2 style="font-size:14px;font-weight:700;margin:14px 0 6px;color:#1e293b">$1</h2>');
  // Listes
  h = h.replace(/^[\-\*] (.+)$/gm, '<li style="margin:2px 0">$1</li>');
  h = h.replace(/(<li[\s\S]*?<\/li>)+/g, m => `<ul style="margin:6px 0;padding-left:18px">${m}</ul>`);
  // Sauts de ligne
  h = h.replace(/\n{2,}/g, '</p><p style="margin:8px 0">');
  h = h.replace(/\n/g, '<br>');
  h = `<p style="margin:0">${h}</p>`;

  return h;
}

// ── Utils ─────────────────────────────────────────────────────────
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function setSendDisabled(disabled) {
  document.getElementById('btn-send').disabled = disabled;
}

function setProviderLabel(text, connected) {
  const label = document.getElementById('provider-label');
  if (!label) return;
  label.textContent = text;
  const dot = label.previousElementSibling;
  if (dot) {
    dot.style.background = connected ? '#16a34a' : '#ef4444';
  }
}

// ── Input & envoi ─────────────────────────────────────────────────
const chatInput = document.getElementById('chat-input');
const btnSend   = document.getElementById('btn-send');

// Auto-resize textarea
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + 'px';
});

// Entrée pour envoyer, Shift+Entrée pour ligne
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage(chatInput.value);
  }
});

btnSend.addEventListener('click', () => sendMessage(chatInput.value));

// ── Chips de suggestions ──────────────────────────────────────────
document.querySelectorAll('.suggestion-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    const q = chip.dataset.q;
    if (!q) return;
    // Basculer vers le chat si on est sur la map
    const chatTab = document.querySelector('[data-tab="chat"]');
    if (chatTab && !document.getElementById('tab-chat').classList.contains('active')) {
      chatTab.click();
    }
    chatInput.value = q;
    chatInput.dispatchEvent(new Event('input'));
    chatInput.focus();
    sendMessage(q);
  });
});

// ── Reset conversation ────────────────────────────────────────────
document.getElementById('btn-reset-chat').addEventListener('click', () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: 'reset' }));
  }
  clearMessages();
  isThinking = false;
  setSendDisabled(false);
});

// ── Init ──────────────────────────────────────────────────────────
connectWS();
