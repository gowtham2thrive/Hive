/**
 * settings.js — Chat model loading/unloading, custom path retention, localStorage recall,
 * and creativity temperature controls.
 */

import MarkdownRenderer from '../../markdown.js';
import { $, state } from '../state.js';
import { showToast } from '../ui.js';

const LAST_MODEL_STORAGE_KEY = 'hive_last_model_path';

function gpuBackendLabel(backend) {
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

export function updateModelUI(info) {
    const dot = $('chatModelDot');
    const text = $('chatModelText');
    const infoCard = $('chatModelInfoCard');
    const unloadBtn = $('chatUnloadModelBtn');
    const msgInput = $('chatMessageInput');
    const sendBtn = $('chatSendBtn');

    if (info && info.loaded) {
        dot?.classList.add('loaded');
        const backendLabel = gpuBackendLabel(info.gpu_backend);
        if (text) text.textContent = `${info.filename || 'Model loaded'} (${backendLabel})`;

        let gpuLayersText = '—';
        if (info.n_gpu_layers === -1) gpuLayersText = 'All layers';
        else if (info.n_gpu_layers === 0) gpuLayersText = 'CPU only';
        else gpuLayersText = `${info.n_gpu_layers} layers`;

        const checkMark = '<span style="color:var(--success, #10b981)">✓</span>';
        const crossMark = '<span style="color:#52525b">✗</span>';

        if (infoCard) {
            infoCard.innerHTML = `
                <div class="chat-model-info-row"><span class="label">Model</span><span class="value">${MarkdownRenderer.escapeHtml(info.filename)}</span></div>
                <div class="chat-model-info-row"><span class="label">Size</span><span class="value">${info.size_mb} MB</span></div>
                <div class="chat-model-info-row"><span class="label">Context</span><span class="value">${info.n_ctx} tokens</span></div>
                <div class="chat-model-info-row"><span class="label">GPU Backend</span><span class="value">${backendLabel}</span></div>
                <div class="chat-model-info-row"><span class="label">GPU Layers</span><span class="value">${gpuLayersText}</span></div>
                <div class="chat-model-info-row"><span class="label">KV Cache</span><span class="value">${(info.kv_dtype || 'f16').toUpperCase()}</span></div>
                <div class="chat-model-info-row"><span class="label">Threads</span><span class="value">${info.n_threads || '—'} / ${info.n_threads_batch || '—'}</span></div>
                <div class="chat-model-info-row"><span class="label">Batch / uBatch</span><span class="value">${info.n_batch || '—'} / ${info.n_ubatch || '—'}</span></div>
                <div class="chat-model-info-row"><span class="label">Flash Attn</span><span class="value">${info.flash_attn ? checkMark : crossMark}</span></div>
                <div class="chat-model-info-row"><span class="label">Memory Map</span><span class="value">${info.use_mmap ? checkMark : crossMark}</span></div>
                <div class="chat-model-info-row"><span class="label">Memory Lock</span><span class="value">${info.use_mlock ? checkMark : crossMark}</span></div>
                <div class="chat-model-info-row"><span class="label">Load time</span><span class="value">${info.load_time_sec}s</span></div>
            `;
            infoCard.style.display = 'block';
        }
        if (unloadBtn) unloadBtn.style.display = 'block';
        if (msgInput) {
            msgInput.disabled = false;
            msgInput.placeholder = 'Send a message…';
        }
        if (sendBtn) sendBtn.disabled = false;
    } else {
        dot?.classList.remove('loaded');
        if (text) text.textContent = 'No model loaded';
        if (infoCard) infoCard.style.display = 'none';
        if (unloadBtn) unloadBtn.style.display = 'none';
        if (msgInput) {
            msgInput.disabled = true;
            msgInput.placeholder = 'Load a model in settings to chat...';
        }
        if (sendBtn) sendBtn.disabled = true;
    }
}

export async function checkModelStatus() {
    try {
        const res = await fetch('/api/chat/model/status');
        const info = await res.json();
        state.chat.isModelLoaded = Boolean(info.loaded);
        state.chat.modelInfo = info;
        updateModelUI(info);
    } catch (err) {
        console.error('[Hive Chat] Model status check failed:', err);
    }
}

export async function refreshModelList() {
    const select = $('chatModelSelect');
    if (!select) return;

    try {
        const res = await fetch('/api/chat/model/list');
        const models = await res.json();
        const prevVal = select.value || localStorage.getItem(LAST_MODEL_STORAGE_KEY) || '';

        select.innerHTML = '<option value="">Select a local model...</option>';
        const seen = new Set();

        models.forEach((m) => {
            seen.add(m.path);
            const opt = document.createElement('option');
            opt.value = m.path;
            opt.textContent = `${m.filename} (${m.size_mb} MB)`;
            select.appendChild(opt);
        });

        // Retain custom browsed paths across tab switches
        state.chat.customModelPaths.forEach((p) => {
            if (!seen.has(p)) {
                seen.add(p);
                const opt = document.createElement('option');
                opt.value = p;
                opt.textContent = p.split(/[/\\]/).pop() || p;
                select.appendChild(opt);
            }
        });

        if (prevVal && seen.has(prevVal)) {
            select.value = prevVal;
        }
    } catch (err) {
        console.error('[Hive Chat] Failed to list models:', err);
    }
}

export async function loadModel() {
    const select = $('chatModelSelect');
    const path = select?.value;
    if (!path) {
        showToast('Select a model first', 'error');
        return;
    }

    const overlay = $('chatLoadingOverlay');
    overlay?.classList.add('visible');

    try {
        const res = await fetch('/api/chat/model/load', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path }),
        });
        const data = await res.json();
        if (res.ok) {
            state.chat.isModelLoaded = true;
            state.chat.modelInfo = data.model;
            updateModelUI(data.model);
            localStorage.setItem(LAST_MODEL_STORAGE_KEY, path);
            showToast(`Model loaded: ${data.model.filename}`, 'success');
        } else {
            showToast(data.detail || 'Failed to load model', 'error');
        }
    } catch {
        showToast('Failed to load model', 'error');
    } finally {
        overlay?.classList.remove('visible');
    }
}

export async function unloadModel() {
    try {
        await fetch('/api/chat/model/unload', { method: 'POST' });
        state.chat.isModelLoaded = false;
        state.chat.modelInfo = {};
        updateModelUI({ loaded: false });
        showToast('Model unloaded', 'info');
    } catch {
        showToast('Failed to unload model', 'error');
    }
}

export async function browseModelFile() {
    try {
        const res = await fetch('/api/chat/model/pick');
        const data = await res.json();
        if (data.selected && data.path) {
            if (!state.chat.customModelPaths.includes(data.path)) {
                state.chat.customModelPaths.push(data.path);
            }
            const select = $('chatModelSelect');
            if (select) {
                if (!Array.from(select.options).some((o) => o.value === data.path)) {
                    const opt = document.createElement('option');
                    opt.value = data.path;
                    opt.textContent = data.path.split(/[/\\]/).pop() || data.path;
                    select.appendChild(opt);
                }
                select.value = data.path;
            }
            showToast('File selected', 'success');
        }
    } catch {
        showToast('File picker failed', 'error');
    }
}

export function bindSettingsEvents(switchViewFn) {
    $('chat-settings-toggle')?.addEventListener('click', () => {
        $('chatSettingsPanel')?.classList.toggle('open');
    });
    $('chatSettingsClose')?.addEventListener('click', () => {
        $('chatSettingsPanel')?.classList.remove('open');
    });
    $('chatModelBadge')?.addEventListener('click', () => {
        $('chatSettingsPanel')?.classList.add('open');
        if (switchViewFn) switchViewFn('chat');
    });

    const slider = $('chatTemperatureSlider');
    if (slider) {
        slider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            state.chat.settings.temperature = val;
            const valEl = $('chatTemperatureValue');
            if (valEl) valEl.textContent = e.target.value;

            const label = $('chatTemperatureLabel');
            if (label) {
                if (val <= 0.1) label.textContent = 'Deterministic';
                else if (val <= 0.4) label.textContent = 'Precise';
                else if (val <= 0.8) label.textContent = 'Balanced';
                else if (val <= 1.3) label.textContent = 'Creative';
                else label.textContent = 'Wild';
            }
        });
    }

    $('chatLoadModelBtn')?.addEventListener('click', loadModel);
    $('chatUnloadModelBtn')?.addEventListener('click', unloadModel);
    $('chatBrowseBtn')?.addEventListener('click', browseModelFile);
}
