/**
 * streaming.js — Two-node incremental DOM streaming + dirty-flag event-driven rAF scheduler.
 *
 * - Stable completed blocks are appended via stableEl.insertAdjacentHTML('beforeend', ...)
 *   and never re-parsed or replaced mid-stream.
 * - Dirty-flag scheduler triggers rAF only when new tokens arrive.
 * - Indented & tilde code fence tracking prevents splitting inside open fences.
 * - Stores original markdown in data-raw for lossless copy-to-clipboard.
 * - Displays TTFT + tok/s completion metrics pill.
 */

import MarkdownRenderer from '../../markdown.js';
import { $, state } from '../state.js';
import { showToast } from '../ui.js';

let currentAssistantMessage = null;
let stableEl = null;
let tailEl = null;
let streamBuffer = '';
let lastRenderedLength = 0;
let stableBufferIndex = 0;
let inCodeFence = false;
let fenceMarker = '```';

let renderRAF = null;
let renderDirty = false;
let lastRenderTime = 0;
let currentRenderInterval = 100;
let userScrolledUp = false;

const INACTIVITY_TIMEOUT_MS = 20000;

let _loadConversations = null;
let _selectConversation = null;

export function injectStreamingDeps({ loadConversations, selectConversation }) {
    _loadConversations = loadConversations;
    _selectConversation = selectConversation;
}

export function autoResizeInput() {
    const ta = $('chatMessageInput');
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`;
}

function scrollToBottom(force = false) {
    const el = $('chatMessagesContainer');
    if (!el) return;
    const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (force || (!userScrolledUp && dist < 160)) {
        if (force) userScrolledUp = false;
        requestAnimationFrame(() => { el.scrollTop = el.scrollHeight; });
    }
}

export function showWelcomeScreen() {
    const container = $('chatMessagesContainer');
    if (!container) return;
    container.innerHTML = `
        <div class="chat-welcome-screen">
            <div class="animated-hive" style="margin-bottom: 2rem;">
                <svg width="60" height="60" viewBox="-4 -6 48 48" xmlns="http://www.w3.org/2000/svg">
                    <path class="hex hex-1" d="M20,4 L27,8 L27,16 L20,20 L13,16 L13,8 Z" />
                    <path class="hex hex-2" d="M13,16 L20,20 L20,28 L13,32 L6,28 L6,20 Z" />
                    <path class="hex hex-3" d="M27,16 L34,20 L34,28 L27,32 L20,28 L20,20 Z" />
                    <circle class="bee" cx="20" cy="18" r="2" />
                </svg>
            </div>
            <h1 class="chat-welcome-title" style="font-weight: 400; color: var(--text-secondary);">How can I help you today?</h1>
        </div>
    `;
}

function createMessageElement(role, content) {
    const div = document.createElement('div');
    div.className = `chat-message ${role}`;

    const avatarText = role === 'user' ? 'U' : '⬡';
    const roleLabel = role === 'user' ? 'You' : 'Hive';
    const renderedContent = role === 'user'
        ? MarkdownRenderer.escapeHtml(content)
        : MarkdownRenderer.render(content);

    div.innerHTML = `
        <div class="chat-message-avatar">${avatarText}</div>
        <div class="chat-message-body">
            <div class="chat-message-role">${roleLabel}${role === 'assistant' ? ' <span class="chat-elapsed-timer"></span>' : ''}</div>
            <div class="chat-message-content">${renderedContent}</div>
        </div>
        <div class="chat-message-actions">
            <button type="button" class="chat-msg-copy-btn" title="Copy">Copy</button>
        </div>
    `;
    const contentEl = div.querySelector('.chat-message-content');
    if (contentEl && content) contentEl.setAttribute('data-raw', content);
    return div;
}

export function addMessageToUI(role, content) {
    const container = $('chatMessagesContainer');
    if (!container) return;
    // Remove welcome screen if present
    container.querySelector('.chat-welcome-screen')?.remove();
    const msgEl = createMessageElement(role, content);
    container.appendChild(msgEl);
    scrollToBottom(true);
}

export function renderMessages(messages) {
    const container = $('chatMessagesContainer');
    if (!container) return;
    container.innerHTML = '';
    if (!messages || messages.length === 0) {
        showWelcomeScreen();
        return;
    }
    const frag = document.createDocumentFragment();
    messages.forEach((m) => frag.appendChild(createMessageElement(m.role, m.content)));
    container.appendChild(frag);
    scrollToBottom(true);
}

function startInactivityWatchdog() {
    return setTimeout(() => {
        if (!state.chat.isStreaming) return;
        const wsAlive = state.chat.ws && state.chat.ws.readyState === WebSocket.OPEN;
        resetStreamingState();
        if (!wsAlive) {
            showToast('Connection lost — reloading conversation', 'error');
            if (state.chat.currentConversationId && _selectConversation) {
                _selectConversation(state.chat.currentConversationId);
            }
        } else {
            showToast('No response from server — try again', 'error');
        }
    }, INACTIVITY_TIMEOUT_MS);
}

export function resetInactivityWatchdog() {
    if (state.chat.inactivityTimeout) clearTimeout(state.chat.inactivityTimeout);
    state.chat.inactivityTimeout = startInactivityWatchdog();
}

function updateElapsedDisplay() {
    if (!state.chat.isStreaming) return;
    const elapsed = Math.round((Date.now() - state.chat.streamStartTime) / 1000);
    if (elapsed >= 3) {
        const timerEl = document.querySelector('#chat-streaming-message .chat-elapsed-timer');
        if (timerEl && !timerEl.classList.contains('cancelling')) {
            timerEl.textContent = `${elapsed}s`;
            timerEl.style.display = 'inline';
        }
    }
}

function findStableSplitPoint() {
    let fenceOpen = inCodeFence;
    let marker = fenceMarker;
    let lastSafeBreak = stableBufferIndex;
    let safeFenceOpen = inCodeFence;
    let safeMarker = fenceMarker;
    const text = streamBuffer;
    let i = stableBufferIndex;

    while (i < text.length - 1) {
        const atLineStart = i === 0 || text[i - 1] === '\n';
        if (atLineStart) {
            let j = i;
            while (j < text.length && (text[j] === ' ' || text[j] === '\t')) j++;
            if (
                j + 2 < text.length &&
                ((text[j] === '`' && text[j + 1] === '`' && text[j + 2] === '`') ||
                 (text[j] === '~' && text[j + 1] === '~' && text[j + 2] === '~'))
            ) {
                const candidate = text.slice(j, j + 3);
                if (!fenceOpen) {
                    fenceOpen = true;
                    marker = candidate;
                } else if (candidate === marker) {
                    fenceOpen = false;
                }
                i = j + 3;
                while (i < text.length && text[i] !== '\n') i++;
                continue;
            }
        }

        if (!fenceOpen && text[i] === '\n' && text[i + 1] === '\n') {
            lastSafeBreak = i + 2;
            safeFenceOpen = fenceOpen;
            safeMarker = marker;
        }
        i++;
    }

    return { splitPoint: lastSafeBreak, fenceState: safeFenceOpen, nextMarker: safeMarker };
}

function doIncrementalRender() {
    if (!currentAssistantMessage || streamBuffer.length <= lastRenderedLength) return;

    if (lastRenderedLength === 0 && stableEl && tailEl) {
        currentAssistantMessage.innerHTML = '';
        currentAssistantMessage.appendChild(stableEl);
        currentAssistantMessage.appendChild(tailEl);
    }

    const { splitPoint, fenceState, nextMarker } = findStableSplitPoint();
    if (splitPoint > stableBufferIndex && stableEl) {
        const newStableChunk = streamBuffer.substring(stableBufferIndex, splitPoint);
        try {
            stableEl.insertAdjacentHTML('beforeend', MarkdownRenderer.render(newStableChunk));
        } catch {
            stableEl.insertAdjacentText('beforeend', newStableChunk);
        }
        stableBufferIndex = splitPoint;
        inCodeFence = fenceState;
        fenceMarker = nextMarker;
    }

    const activeTail = streamBuffer.substring(stableBufferIndex);
    if (tailEl) {
        try {
            tailEl.innerHTML = activeTail ? MarkdownRenderer.render(activeTail) : '';
        } catch {
            tailEl.textContent = activeTail;
        }
    }

    lastRenderedLength = streamBuffer.length;
    scrollToBottom();

    if (streamBuffer.length > 20000) currentRenderInterval = 380;
    else if (streamBuffer.length > 5000) currentRenderInterval = 220;
    else currentRenderInterval = 100;
}

function scheduleRender() {
    if (!state.chat.isStreaming || !renderDirty || renderRAF !== null) return;

    renderRAF = requestAnimationFrame((ts) => {
        renderRAF = null;
        if (!state.chat.isStreaming || !currentAssistantMessage) return;

        if (ts - lastRenderTime >= currentRenderInterval || lastRenderedLength === 0) {
            renderDirty = false;
            try {
                doIncrementalRender();
            } catch (err) {
                console.error('[Hive Chat] Incremental render error:', err);
            }
            lastRenderTime = ts;
        }
        // Only reschedule if more unrendered tokens remain
        if (renderDirty) scheduleRender();
    });
}

export function startStreaming() {
    state.chat.isStreaming = true;
    const sendBtn = $('chatSendBtn');
    const stopBtn = $('chatStopBtn');
    if (sendBtn) sendBtn.style.display = 'none';
    if (stopBtn) stopBtn.style.display = 'flex';

    streamBuffer = '';
    lastRenderedLength = 0;
    stableBufferIndex = 0;
    inCodeFence = false;
    fenceMarker = '```';
    currentRenderInterval = 100;
    lastRenderTime = 0;
    renderDirty = false;
    userScrolledUp = false;

    state.chat.inactivityTimeout = startInactivityWatchdog();
    state.chat.streamStartTime = Date.now();
    state.chat.elapsedInterval = setInterval(updateElapsedDisplay, 1000);

    const container = $('chatMessagesContainer');
    container?.querySelector('.chat-welcome-screen')?.remove();

    const msgEl = createMessageElement('assistant', '');
    msgEl.id = 'chat-streaming-message';
    const contentEl = msgEl.querySelector('.chat-message-content');
    contentEl.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
    container?.appendChild(msgEl);

    stableEl = document.createElement('div');
    stableEl.className = 'render-stable';
    tailEl = document.createElement('div');
    tailEl.className = 'render-tail';
    currentAssistantMessage = contentEl;

    scrollToBottom(true);
}

export function updateStreamingStatus(message) {
    if (currentAssistantMessage && lastRenderedLength === 0 && message) {
        const indicator = currentAssistantMessage.querySelector('.typing-indicator');
        if (indicator) {
            indicator.innerHTML = `<span></span><span></span><span></span><span class="typing-label">${MarkdownRenderer.escapeHtml(message)}</span>`;
        }
    }
}

export function appendToken(token) {
    if (!currentAssistantMessage || !token) return;
    streamBuffer += token.replace(/\r\n?/g, '\n');
    renderDirty = true;
    scheduleRender();
}

function clearTimers() {
    if (state.chat.cancelTimeout) { clearTimeout(state.chat.cancelTimeout); state.chat.cancelTimeout = null; }
    if (state.chat.inactivityTimeout) { clearTimeout(state.chat.inactivityTimeout); state.chat.inactivityTimeout = null; }
    if (state.chat.elapsedInterval) { clearInterval(state.chat.elapsedInterval); state.chat.elapsedInterval = null; }
    if (renderRAF !== null) { cancelAnimationFrame(renderRAF); renderRAF = null; }
    renderDirty = false;
}

function _finalizeStreamingShell() {
    state.chat.isStreaming = false;
    const sendBtn = $('chatSendBtn');
    const stopBtn = $('chatStopBtn');
    if (sendBtn) sendBtn.style.display = 'flex';
    if (stopBtn) stopBtn.style.display = 'none';
    clearTimers();
}

function _clearStreamingRefs() {
    currentAssistantMessage = null;
    stableEl = null;
    tailEl = null;
    streamBuffer = '';
    lastRenderedLength = 0;
    stableBufferIndex = 0;
    inCodeFence = false;
}

export function finishStreaming(convId, fullContent, metrics, { cancelled = false } = {}) {
    _finalizeStreamingShell();

    const finalMarkdown = (fullContent || streamBuffer).replace(/\r\n?/g, '\n');
    if (currentAssistantMessage && finalMarkdown) {
        currentAssistantMessage.innerHTML = MarkdownRenderer.render(finalMarkdown);
        currentAssistantMessage.setAttribute('data-raw', finalMarkdown);
    } else if (currentAssistantMessage) {
        const emptyMsg = cancelled
            ? 'Generation stopped.'
            : 'No response generated. Try rephrasing your message.';
        currentAssistantMessage.innerHTML =
            `<p class="md-paragraph" style="color: var(--text-secondary); font-style: italic;">${emptyMsg}</p>`;
    }

    const streamingMsg = $('chat-streaming-message');
    if (streamingMsg) {
        const timerEl = streamingMsg.querySelector('.chat-elapsed-timer');
        if (timerEl) timerEl.style.display = 'none';

        if (metrics && (metrics.generation_tps || metrics.ttft_ms)) {
            const parts = [];
            if (metrics.ttft_ms) parts.push(`TTFT ${metrics.ttft_ms}ms`);
            if (metrics.generation_tps) parts.push(`${metrics.generation_tps} tok/s`);
            const body = streamingMsg.querySelector('.chat-message-body');
            if (body && parts.length > 0) {
                const pill = document.createElement('div');
                pill.className = 'chat-msg-metrics';
                pill.textContent = parts.join(' • ');
                body.appendChild(pill);
            }
        }
        streamingMsg.removeAttribute('id');
    }

    _clearStreamingRefs();

    if (convId && !state.chat.currentConversationId) {
        state.chat.currentConversationId = convId;
    }
    if (_loadConversations) _loadConversations();
    scrollToBottom(true);
}

export function finishStreamingError(errorMessage) {
    _finalizeStreamingShell();

    const streamingMsg = $('chat-streaming-message');
    if (currentAssistantMessage) {
        if (streamBuffer) {
            currentAssistantMessage.innerHTML =
                MarkdownRenderer.render(streamBuffer) +
                `<p class="md-paragraph" style="color: var(--error, #ef4444); margin-top: 0.5rem;">${MarkdownRenderer.escapeHtml(errorMessage || 'Generation interrupted.')}</p>`;
            currentAssistantMessage.setAttribute('data-raw', streamBuffer);
        } else {
            currentAssistantMessage.innerHTML =
                `<p class="md-paragraph" style="color: var(--error, #ef4444); font-style: italic;">${MarkdownRenderer.escapeHtml(errorMessage || 'An error occurred')}</p>`;
        }
    }
    if (streamingMsg) {
        const timerEl = streamingMsg.querySelector('.chat-elapsed-timer');
        if (timerEl) timerEl.style.display = 'none';
        streamingMsg.removeAttribute('id');
    }

    _clearStreamingRefs();
    scrollToBottom(true);
}

export function resetStreamingState() {
    _finalizeStreamingShell();

    if (currentAssistantMessage && streamBuffer) {
        currentAssistantMessage.innerHTML = MarkdownRenderer.render(streamBuffer);
        currentAssistantMessage.setAttribute('data-raw', streamBuffer);
    }

    const streamingMsg = $('chat-streaming-message');
    if (streamingMsg) {
        const timerEl = streamingMsg.querySelector('.chat-elapsed-timer');
        if (timerEl) timerEl.style.display = 'none';
        streamingMsg.removeAttribute('id');
    }

    _clearStreamingRefs();
}

export function stopGeneration() {
    if (!state.chat.isStreaming) return;
    if (state.chat.ws && state.chat.ws.readyState === WebSocket.OPEN) {
        try { state.chat.ws.send(JSON.stringify({ type: 'cancel' })); } catch {}
    }
    const stopBtn = $('chatStopBtn');
    if (stopBtn) stopBtn.style.display = 'none';

    const streamingMsg = $('chat-streaming-message');
    if (streamingMsg) {
        const timerEl = streamingMsg.querySelector('.chat-elapsed-timer');
        if (timerEl) {
            timerEl.textContent = 'cancelling…';
            timerEl.style.display = 'inline';
            timerEl.classList.add('cancelling');
        }
        if (currentAssistantMessage && streamBuffer.length === 0) {
            currentAssistantMessage.innerHTML =
                '<div class="cancelling-indicator"><span class="cancel-pulse"></span> Cancelling…</div>';
        }
    }

    state.chat.cancelTimeout = setTimeout(() => {
        if (state.chat.isStreaming) {
            if (state.chat.ws && state.chat.ws.readyState === WebSocket.OPEN) {
                try { state.chat.ws.send(JSON.stringify({ type: 'cancel' })); } catch {}
            }
            resetStreamingState();
            showToast('Generation timed out', 'info');
        }
    }, 8000);
}

export function bindScrollTracking() {
    const container = $('chatMessagesContainer');
    if (!container) return;
    container.addEventListener('scroll', () => {
        if (state.chat.isStreaming) {
            const dist = container.scrollHeight - container.scrollTop - container.clientHeight;
            userScrolledUp = dist > 160;
        }
    });
}
