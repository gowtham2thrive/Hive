/**
 * app.js — Thin ES Module coordinator for Hive (Discover, Downloads, Chat).
 */

import { $, dom, state } from './modules/state.js';
import { initGlobalDelegatedHandlers, renderIcons, showToast } from './modules/ui.js';
import { initDiscover } from './modules/discover.js';
import { initDownloads } from './modules/downloads.js';
import {
    bindConversationEvents,
    handleConversationCreated,
    loadConversations,
    selectConversation,
} from './modules/chat/conversations.js';
import {
    addMessageToUI,
    appendToken,
    autoResizeInput,
    bindScrollTracking,
    finishStreaming,
    injectStreamingDeps,
    resetInactivityWatchdog,
    resetStreamingState,
    showWelcomeScreen,
    startStreaming,
    stopGeneration,
    updateStreamingStatus,
} from './modules/chat/streaming.js';
import {
    bindSettingsEvents,
    checkModelStatus,
    refreshModelList,
} from './modules/chat/settings.js';
import {
    bindHardwareEvents,
    loadHardwareInfo,
} from './modules/chat/hardware-panel.js';

injectStreamingDeps({ loadConversations, selectConversation });

// ── View Switching ─────────────────────────────────────────────────

function switchView(view) {
    state.activeView = view;
    const views = [dom.viewDiscover, dom.viewDownloads, dom.viewChat];
    const navs = [dom.navDiscover, dom.navDownloads, dom.navChat];

    navs.forEach((n) => n?.classList.remove('active'));
    views.forEach((v) => {
        v?.classList.remove('active');
        v?.classList.add('hidden');
    });

    const targetMap = {
        discover: [dom.navDiscover, dom.viewDiscover],
        downloads: [dom.navDownloads, dom.viewDownloads],
        chat: [dom.navChat, dom.viewChat],
    };

    const pair = targetMap[view];
    if (pair) {
        pair[0]?.classList.add('active');
        pair[1]?.classList.remove('hidden');
        requestAnimationFrame(() => pair[1]?.classList.add('active'));
    }

    if (view === 'chat') {
        if (!state.chat.initialized) {
            initChat();
        } else {
            refreshModelList();
        }
    }
}

// ── Chat WebSocket & Dispatch ──────────────────────────────────────

function connectChatWebSocket() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${location.host}/ws/chat`);
    state.chat.ws = ws;

    ws.onopen = () => {
        state.chat.reconnectAttempts = 0;
    };

    ws.onmessage = (event) => {
        try {
            handleChatWSMessage(JSON.parse(event.data));
        } catch (err) {
            console.error('[Hive Chat] WS parse error:', err);
        }
    };

    ws.onclose = () => {
        if (state.chat.isStreaming) resetStreamingState();
        if (state.chat.reconnectAttempts < state.chat.maxReconnectAttempts) {
            const delay = Math.min(1000 * Math.pow(2, state.chat.reconnectAttempts), 10000);
            state.chat.reconnectAttempts++;
            setTimeout(connectChatWebSocket, delay);
        }
    };
}

function handleChatWSMessage(data) {
    if (state.chat.isStreaming) {
        resetInactivityWatchdog();
    }

    switch (data.type) {
        case 'token':
            appendToken(data.content);
            break;
        case 'status':
            updateStreamingStatus(data.message);
            break;
        case 'done':
            finishStreaming(data.conversation_id, data.full_content, data.metrics);
            break;
        case 'conversation_created':
            handleConversationCreated(data.conversation);
            break;
        case 'heartbeat':
            break;
        case 'cancelled':
            finishStreaming();
            showToast('Generation stopped', 'info');
            break;
        case 'error':
            finishStreaming();
            showToast(data.message || 'An error occurred', 'error');
            break;
    }
}

function sendChatMessage() {
    const input = $('chatMessageInput');
    const content = (input?.value || '').trim();
    if (!content || state.chat.isStreaming) return;

    if (!state.chat.isModelLoaded) {
        showToast('Load a model first (click ⚙ Settings → Model)', 'error');
        return;
    }
    if (!state.chat.ws || state.chat.ws.readyState !== WebSocket.OPEN) {
        showToast('Reconnecting to server...', 'error');
        return;
    }

    addMessageToUI('user', content);
    input.value = '';
    autoResizeInput();
    startStreaming();

    try {
        state.chat.ws.send(JSON.stringify({
            conversation_id: state.chat.currentConversationId,
            message: content,
            temperature: state.chat.settings.temperature,
        }));
    } catch {
        resetStreamingState();
        showToast('Failed to send — reconnecting...', 'error');
    }
}

function initChat() {
    state.chat.initialized = true;

    bindConversationEvents();
    bindSettingsEvents(switchView);
    bindHardwareEvents();
    bindScrollTracking();

    $('chatSendBtn')?.addEventListener('click', sendChatMessage);
    $('chatStopBtn')?.addEventListener('click', stopGeneration);

    const msgInput = $('chatMessageInput');
    if (msgInput) {
        msgInput.addEventListener('input', autoResizeInput);
        msgInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || (!e.shiftKey && !e.ctrlKey && !e.metaKey))) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    showWelcomeScreen();
    connectChatWebSocket();
    loadConversations();
    checkModelStatus();
    refreshModelList();
    loadHardwareInfo();
}

// ── Bootstrap ──────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    renderIcons(document);
    initGlobalDelegatedHandlers();

    dom.navDiscover?.addEventListener('click', () => switchView('discover'));
    dom.navDownloads?.addEventListener('click', () => switchView('downloads'));
    dom.navChat?.addEventListener('click', () => switchView('chat'));

    initDiscover();
    initDownloads();
});
