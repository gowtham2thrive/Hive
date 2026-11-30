/**
 * settings.js — Chat model loading/unloading, custom path retention, localStorage recall,
 * and creativity temperature controls.
 */

import MarkdownRenderer from '../../markdown.js';
import { $, state } from '../state.js';
import { showToast } from '../ui.js';
import { resetStreamingState } from './streaming.js';

const LAST_MODEL_STORAGE_KEY = 'hive_last_model_path';
const EXPLICIT_UNLOAD_STORAGE_KEY = 'hive_model_explicitly_unloaded';

let _isModelActionPending = false;
let _isBrowsing = false;
let _autoRestoreFailed = false;

function _setModelButtonsDisabled(disabled) {
    const loadBtn = $('chatLoadModelBtn');
    const unloadBtn = $('chatUnloadModelBtn');
    const browseBtn = $('chatBrowseBtn');
    if (loadBtn) loadBtn.disabled = disabled;
    if (unloadBtn) unloadBtn.disabled = disabled;
    if (browseBtn) browseBtn.disabled = disabled;
}

function _rememberCustomPath(path) {
    if (!path) return;
    if (!state.chat.customModelPaths.includes(path)) {
        state.chat.customModelPaths.push(path);
    }
}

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

function updateModelUI(info) {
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

export async function checkModelStatus({ autoRestore = false } = {}) {
    try {
        const res = await fetch('/api/chat/model/status');
        if (!res.ok) throw new Error(`Status HTTP ${res.status}`);
        const info = await res.json();
        state.chat.isModelLoaded = Boolean(info.loaded);
        state.chat.modelInfo = info;
        updateModelUI(info);

        if (info.loaded && info.path) {
            _autoRestoreFailed = false;
            localStorage.setItem(LAST_MODEL_STORAGE_KEY, info.path);
            localStorage.removeItem(EXPLICIT_UNLOAD_STORAGE_KEY);
            _rememberCustomPath(info.path);
        } else if (autoRestore && !_autoRestoreFailed && !_isModelActionPending) {
            const explicitlyUnloaded = localStorage.getItem(EXPLICIT_UNLOAD_STORAGE_KEY) === 'true';
            const lastPath = localStorage.getItem(LAST_MODEL_STORAGE_KEY);
            if (!explicitlyUnloaded && lastPath) {
                await _loadModelPath(lastPath, { isAutoRestore: true });
            }
        }
    } catch (err) {
        console.error('[Hive Chat] Model status check failed:', err);
        state.chat.isModelLoaded = false;
        state.chat.modelInfo = {};
        _setModelError('');
        updateModelUI({ loaded: false });
    }
}

export async function refreshModelList() {
    const select = $('chatModelSelect');
    if (!select) return;

    try {
        const res = await fetch('/api/chat/model/list');
        if (!res.ok) throw new Error(`Model list HTTP ${res.status}`);
        const models = await res.json();
        if (!Array.isArray(models)) return;

        const loadedPath = state.chat.isModelLoaded ? (state.chat.modelInfo?.path || '') : '';
        const savedPath = localStorage.getItem(LAST_MODEL_STORAGE_KEY) || '';
        const prevVal = loadedPath || select.value || savedPath;

        select.innerHTML = '<option value="">Select a local model...</option>';
        const seen = new Set();
        let firstModelPath = '';

        models.forEach((m) => {
            if (!m?.path || seen.has(m.path)) return;
            seen.add(m.path);
            if (!firstModelPath) firstModelPath = m.path;
            const opt = document.createElement('option');
            opt.value = m.path;
            opt.textContent = `${m.filename} (${m.size_mb} MB)`;
            select.appendChild(opt);
        });

        // Retain custom browsed paths, loaded custom path, and remembered last path across reloads
        const extraPaths = [
            ...state.chat.customModelPaths,
            ...(loadedPath ? [loadedPath] : []),
            ...(savedPath ? [savedPath] : []),
        ];
        extraPaths.forEach((p) => {
            if (p && !seen.has(p)) {
                seen.add(p);
                if (!firstModelPath) firstModelPath = p;
                const opt = document.createElement('option');
                opt.value = p;
                opt.textContent = p.split(/[/\\]/).pop() || p;
                select.appendChild(opt);
            }
        });

        if (prevVal && seen.has(prevVal)) {
            select.value = prevVal;
        } else if (firstModelPath) {
            select.value = firstModelPath;
        }
    } catch (err) {
        console.error('[Hive Chat] Failed to list models:', err);
    }
}

function _setModelError(message = '') {
    const errEl = $('chatModelError');
    if (!errEl) return;
    if (message) {
        errEl.textContent = message;
        errEl.style.display = 'block';
    } else {
        errEl.textContent = '';
        errEl.style.display = 'none';
    }
}

async function _loadModelPath(path, { isAutoRestore = false } = {}) {
    if (!path || _isModelActionPending) return false;

    _isModelActionPending = true;
    _setModelButtonsDisabled(true);
    if (!isAutoRestore) _setModelError('');
    const overlay = $('chatLoadingOverlay');
    overlay?.classList.add('visible');

    try {
        const res = await fetch('/api/chat/model/load', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path }),
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.model && data.model.loaded) {
            _autoRestoreFailed = false;
            _setModelError('');
            state.chat.isModelLoaded = true;
            state.chat.modelInfo = data.model;
            updateModelUI(data.model);
            localStorage.setItem(LAST_MODEL_STORAGE_KEY, path);
            localStorage.removeItem(EXPLICIT_UNLOAD_STORAGE_KEY);
            _rememberCustomPath(path);
            await refreshModelList();
            showToast(
                isAutoRestore
                    ? `Restored last model: ${data.model.filename}`
                    : `Model loaded: ${data.model.filename}`,
                'success'
            );
            return true;
        }

        if (isAutoRestore) {
            _autoRestoreFailed = true;
        }
        if (res.status === 404) {
            if (localStorage.getItem(LAST_MODEL_STORAGE_KEY) === path) {
                localStorage.removeItem(LAST_MODEL_STORAGE_KEY);
            }
            state.chat.customModelPaths = state.chat.customModelPaths.filter((p) => p !== path);
        }
        const errMsg = data.detail || (isAutoRestore ? 'Could not auto-restore previous model' : `Failed to load model (${res.status})`);
        await checkModelStatus({ autoRestore: false });
        if (res.status === 404) {
            await refreshModelList();
        }
        if (!isAutoRestore) _setModelError(errMsg);
        showToast(errMsg, isAutoRestore ? 'info' : 'error');
        return false;
    } catch (err) {
        if (isAutoRestore) _autoRestoreFailed = true;
        const errMsg = isAutoRestore ? 'Could not auto-restore previous model' : `Failed to load model: ${err?.message || 'network error'}`;
        await checkModelStatus({ autoRestore: false });
        if (!isAutoRestore) _setModelError(errMsg);
        showToast(errMsg, isAutoRestore ? 'info' : 'error');
        return false;
    } finally {
        overlay?.classList.remove('visible');
        _isModelActionPending = false;
        _setModelButtonsDisabled(false);
    }
}

async function loadModel() {
    const select = $('chatModelSelect');
    const path = select?.value;
    if (!path) {
        showToast('Select a model first', 'error');
        return;
    }
    await _loadModelPath(path, { isAutoRestore: false });
}

async function unloadModel() {
    if (_isModelActionPending) return;
    _isModelActionPending = true;
    _setModelButtonsDisabled(true);
    try {
        const res = await fetch('/api/chat/model/unload', { method: 'POST' });
        if (!res.ok) throw new Error(`Unload HTTP ${res.status}`);
        if (state.chat.isStreaming) {
            resetStreamingState();
        }
        state.chat.isModelLoaded = false;
        state.chat.modelInfo = {};
        _setModelError('');
        updateModelUI({ loaded: false });
        localStorage.setItem(EXPLICIT_UNLOAD_STORAGE_KEY, 'true');
        showToast('Model unloaded', 'info');
    } catch {
        showToast('Failed to unload model', 'error');
    } finally {
        _isModelActionPending = false;
        _setModelButtonsDisabled(false);
    }
}

async function browseModelFile() {
    if (_isBrowsing || _isModelActionPending) return;
    _isBrowsing = true;
    const browseBtn = $('chatBrowseBtn');
    if (browseBtn) browseBtn.disabled = true;
    try {
        const res = await fetch('/api/chat/model/pick');
        if (!res.ok) throw new Error(`Picker HTTP ${res.status}`);
        const data = await res.json();
        if (data.selected && data.path) {
            _rememberCustomPath(data.path);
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
    } finally {
        _isBrowsing = false;
        if (browseBtn && !_isModelActionPending) browseBtn.disabled = false;
    }
}

function _applyTemperatureDisplay(rawValue) {
    const val = parseFloat(rawValue);
    if (Number.isNaN(val)) return;
    state.chat.settings.temperature = val;
    const valEl = $('chatTemperatureValue');
    if (valEl) valEl.textContent = String(rawValue);

    const label = $('chatTemperatureLabel');
    if (label) {
        if (val <= 0.1) label.textContent = 'Deterministic';
        else if (val <= 0.4) label.textContent = 'Precise';
        else if (val <= 0.8) label.textContent = 'Balanced';
        else if (val <= 1.3) label.textContent = 'Creative';
        else label.textContent = 'Wild';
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
        _applyTemperatureDisplay(slider.value);
        slider.addEventListener('input', (e) => {
            _applyTemperatureDisplay(e.target.value);
        });
    }

    $('chatLoadModelBtn')?.addEventListener('click', loadModel);
    $('chatUnloadModelBtn')?.addEventListener('click', unloadModel);
    $('chatBrowseBtn')?.addEventListener('click', browseModelFile);
}
