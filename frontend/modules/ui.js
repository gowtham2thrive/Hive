/**
 * ui.js — Scoped Feather icon rendering, toast notifications, formatters,
 * and delegated clipboard handlers.
 */

import { $ } from './state.js';

let _toastTimer = null;

/**
 * Render [data-feather] placeholders strictly within `root` using feather.icons[name].toSvg(),
 * avoiding full-document querySelectorAll scans.
 */
export function renderIcons(root = document) {
    const featherApi = window.feather;
    if (!featherApi || !featherApi.icons || !root) return;

    const nodes = root.querySelectorAll('[data-feather]');
    nodes.forEach((el) => {
        const name = el.getAttribute('data-feather');
        const icon = featherApi.icons[name];
        if (!icon) return;

        const attrs = {};
        for (const attr of el.attributes) {
            if (attr.name !== 'data-feather') {
                attrs[attr.name] = attr.value;
            }
        }
        el.outerHTML = icon.toSvg(attrs);
    });
}

export function showToast(message, type = 'info') {
    const toast = $('chatToast');
    if (!toast) return;
    clearTimeout(_toastTimer);
    toast.textContent = message;
    toast.className = `chat-toast visible ${type}`;
    _toastTimer = setTimeout(() => {
        toast.classList.remove('visible');
    }, type === 'error' ? 7000 : 3500);
}

export function gpuBackendLabel(backend) {
    const labels = {
        cuda: 'CUDA',
        metal: 'Metal',
        sycl: 'SYCL',
        rocm: 'ROCm',
        vulkan: 'Vulkan',
        none: 'CPU',
    };
    return labels[backend] || (backend || 'CPU').toUpperCase();
}

export function formatNumber(num) {
    if (num === undefined || num === null) return '0';
    if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
    if (num >= 1_000) return `${(num / 1_000).toFixed(1)}k`;
    return String(num);
}

export function formatBytes(bytes, decimals = 2) {
    if (!+bytes) return '0 B';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.min(sizes.length - 1, Math.floor(Math.log(bytes) / Math.log(k)));
    return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
}

export function formatEta(seconds) {
    if (seconds === null || seconds === undefined || seconds < 0) return '';
    if (seconds < 60) return `${Math.ceil(seconds)}s`;
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    if (mins < 60) return `${mins}m ${secs}s`;
    const hrs = Math.floor(mins / 60);
    return `${hrs}h ${mins % 60}m`;
}

export function initGlobalDelegatedHandlers() {
    document.addEventListener('click', (e) => {
        const codeCopyBtn = e.target.closest('.md-copy-btn');
        if (codeCopyBtn) {
            const codeEl = codeCopyBtn.closest('.md-code-block')?.querySelector('code');
            if (codeEl && navigator.clipboard?.writeText) {
                navigator.clipboard.writeText(codeEl.textContent || '').then(() => {
                    codeCopyBtn.textContent = 'Copied!';
                    setTimeout(() => { codeCopyBtn.textContent = 'Copy'; }, 1500);
                }).catch(() => {});
            }
            return;
        }

        const msgCopyBtn = e.target.closest('.chat-msg-copy-btn');
        if (msgCopyBtn) {
            const contentEl = msgCopyBtn.closest('.chat-message')?.querySelector('.chat-message-content');
            if (contentEl && navigator.clipboard?.writeText) {
                const raw = contentEl.getAttribute('data-raw') || contentEl.innerText || '';
                navigator.clipboard.writeText(raw).then(() => {
                    msgCopyBtn.textContent = 'Copied!';
                    setTimeout(() => { msgCopyBtn.textContent = 'Copy'; }, 1500);
                }).catch(() => {});
            }
        }
    });
}
