/**
 * conversations.js — Chat conversation CRUD, optimistic creation, and sidebar filtering.
 */

import MarkdownRenderer from '../../markdown.js';
import { $, state } from '../state.js';
import { showToast } from '../ui.js';
import { renderMessages, showWelcomeScreen } from './streaming.js';

export async function loadConversations() {
    try {
        const res = await fetch('/api/chat/conversations');
        state.chat.conversations = await res.json();
        renderConversationList($('chatSearchInput')?.value || '');
    } catch (err) {
        console.error('[Hive Chat] Failed to load conversations:', err);
    }
}

export function renderConversationList(filter = '') {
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

    list.innerHTML = filtered.map((conv) => `
        <div class="chat-conv-item ${conv.id === state.chat.currentConversationId ? 'active' : ''}" data-id="${conv.id}">
            <span class="chat-conv-title">${MarkdownRenderer.escapeHtml(conv.title)}</span>
            <button type="button" class="chat-conv-delete" data-delete-id="${conv.id}" title="Delete">✕</button>
        </div>
    `).join('');
}

export async function selectConversation(convId) {
    state.chat.currentConversationId = convId;
    renderConversationList($('chatSearchInput')?.value || '');

    const conv = state.chat.conversations.find((c) => c.id === convId);
    const titleEl = $('chatTitle');
    if (conv && titleEl) titleEl.textContent = conv.title;

    try {
        const res = await fetch(`/api/chat/conversations/${encodeURIComponent(convId)}`);
        const data = await res.json();
        renderMessages(data.messages || []);
    } catch (err) {
        console.error('[Hive Chat] Failed to load conversation:', err);
        showToast('Failed to load conversation', 'error');
    }
}

export function newChat() {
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

export async function deleteConversation(convId) {
    try {
        await fetch(`/api/chat/conversations/${encodeURIComponent(convId)}`, { method: 'DELETE' });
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
}
