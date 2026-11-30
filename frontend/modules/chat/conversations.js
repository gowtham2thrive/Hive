/**
 * conversations.js — Chat conversation CRUD, optimistic creation, and sidebar filtering.
 */

import MarkdownRenderer from '../../markdown.js';
import { $, state } from '../state.js';
import { showToast } from '../ui.js';
import { renderMessages, resetStreamingState, showWelcomeScreen, stopGeneration } from './streaming.js';

function _abortActiveStreamForSwitch() {
    if (!state.chat.isStreaming) return;
    stopGeneration();
    resetStreamingState();
}

export async function loadConversations() {
    try {
        const res = await fetch('/api/chat/conversations');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (!Array.isArray(data)) throw new Error('Invalid conversations payload');
        state.chat.conversations = data;
        renderConversationList($('chatSearchInput')?.value || '');
        if (state.chat.currentConversationId) {
            const current = data.find((c) => c.id === state.chat.currentConversationId);
            const titleEl = $('chatTitle');
            if (current && titleEl) titleEl.textContent = current.title;
        }
    } catch (err) {
        console.error('[Hive Chat] Failed to load conversations:', err);
    }
}

function renderConversationList(filter = '') {
    const list = $('chatConversationList');
    if (!list) return;

    if (state.chat.conversations.length === 0) {
        list.innerHTML = '<div class="chat-empty-convs">No conversations yet</div>';
        return;
    }

    const q = filter.trim().toLowerCase();
    const filtered = q
        ? state.chat.conversations.filter((c) => (c.title || '').toLowerCase().includes(q))
        : state.chat.conversations;

    if (filtered.length === 0) {
        list.innerHTML = `<div class="chat-empty-convs">${q ? 'No matches found' : 'No conversations yet'}</div>`;
        return;
    }

    list.innerHTML = filtered.map((conv) => {
        const safeId = MarkdownRenderer.escapeHtml(conv.id);
        return `
        <div class="chat-conv-item ${conv.id === state.chat.currentConversationId ? 'active' : ''}" data-id="${safeId}">
            <span class="chat-conv-title">${MarkdownRenderer.escapeHtml(conv.title)}</span>
            <button type="button" class="chat-conv-delete" data-delete-id="${safeId}" title="Delete">✕</button>
        </div>
    `;
    }).join('');
}

export async function selectConversation(convId) {
    if (state.chat.isStreaming && state.chat.currentConversationId !== convId) {
        _abortActiveStreamForSwitch();
    }
    state.chat.currentConversationId = convId;
    renderConversationList($('chatSearchInput')?.value || '');

    const conv = state.chat.conversations.find((c) => c.id === convId);
    const titleEl = $('chatTitle');
    if (conv && titleEl) titleEl.textContent = conv.title;

    try {
        const res = await fetch(`/api/chat/conversations/${encodeURIComponent(convId)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (state.chat.currentConversationId !== convId) return;
        renderMessages(data.messages || []);
    } catch (err) {
        if (state.chat.currentConversationId !== convId) return;
        console.error('[Hive Chat] Failed to load conversation:', err);
        showToast('Failed to load conversation', 'error');
    }
}

function newChat() {
    _abortActiveStreamForSwitch();
    state.chat.currentConversationId = null;
    const titleEl = $('chatTitle');
    if (titleEl) titleEl.textContent = 'New Chat';
    renderConversationList($('chatSearchInput')?.value || '');
    showWelcomeScreen();
    $('chatMessageInput')?.focus();
}

export function handleConversationCreated(conv) {
    if (!conv || !conv.id) return;
    state.chat.currentConversationId = conv.id;
    const titleEl = $('chatTitle');
    if (titleEl) titleEl.textContent = conv.title || 'New Chat';

    // Optimistic prepend so the new chat appears immediately in sidebar during streaming
    if (!state.chat.conversations.some((c) => c.id === conv.id)) {
        state.chat.conversations.unshift(conv);
        renderConversationList($('chatSearchInput')?.value || '');
    }
}

async function deleteConversation(convId) {
    if (state.chat.isStreaming && state.chat.currentConversationId === convId) {
        _abortActiveStreamForSwitch();
    }
    try {
        const res = await fetch(`/api/chat/conversations/${encodeURIComponent(convId)}`, { method: 'DELETE' });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        if (state.chat.currentConversationId === convId) newChat();
        await loadConversations();
    } catch {
        showToast('Failed to delete conversation', 'error');
    }
}

export function bindConversationEvents() {
    const list = $('chatConversationList');
    if (list) {
        list.addEventListener('click', (e) => {
            const delBtn = e.target.closest('.chat-conv-delete');
            if (delBtn) {
                e.stopPropagation();
                deleteConversation(delBtn.dataset.deleteId);
                return;
            }
            const item = e.target.closest('.chat-conv-item');
            if (item) selectConversation(item.dataset.id);
        });
    }

    $('chat-new-btn')?.addEventListener('click', newChat);
    $('chatSearchInput')?.addEventListener('input', (e) => {
        renderConversationList(e.target.value);
    });
    window.addEventListener('hive:conversations-changed', () => loadConversations());
    window.addEventListener('hive:conversation-reload', (e) => {
        if (e.detail?.convId) selectConversation(e.detail.convId);
    });
}
