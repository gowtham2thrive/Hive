/**
 * hardware-panel.js — Multi-GPU inventory rendering and SSE GPU rebuild modal.
 */

import MarkdownRenderer from '../../markdown.js';
import { $ } from '../state.js';
import { renderIcons, showToast } from '../ui.js';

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

let _hardwareLoaded = false;

export function isHardwareLoaded() {
    return _hardwareLoaded;
}

export async function loadHardwareInfo(force = false) {
    const systemInfo = $('chatSystemInfo');
    const systemWarning = $('chatSystemWarning');
    const systemActions = $('chatSystemActions');
    const rebuildBtn = $('chatRebuildGPUBtn');
    if (!systemInfo) return false;

    try {
        const url = force ? '/api/chat/hardware?force=true' : '/api/chat/hardware';
        const res = await fetch(url);
        const hw = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(hw.detail || `Hardware HTTP ${res.status}`);

        const backendLabel = gpuBackendLabel(hw.gpu_backend);
        let badgeClass = 'cpu';
        if (hw.backend_mismatch) badgeClass = 'mismatch';
        else if (hw.gpu_backend && hw.gpu_backend !== 'none') badgeClass = 'active';

        const vramText = hw.vram_total_mb > 0 ? `${hw.vram_free_mb} / ${hw.vram_total_mb} MB` : '—';
        const gpus = Array.isArray(hw.all_gpus) ? hw.all_gpus : [];

        let inventoryHtml = '';
        if (gpus.length > 0) {
            inventoryHtml = '<div class="gpu-inventory-list">';
            gpus.forEach((g) => {
                const statusPill = g.usable_for_llama
                    ? `<span class="gpu-pill active">Active #${g.llama_index ?? 0}</span>`
                    : `<span class="gpu-pill excluded" title="${MarkdownRenderer.escapeHtml(g.exclusion_reason || '')}">Excluded</span>`;
                const vramGb = g.vram_total_mb > 0 ? `${(g.vram_total_mb / 1024).toFixed(1)} GB` : 'Shared';
                inventoryHtml += `
                    <div class="gpu-inventory-item ${g.usable_for_llama ? '' : 'excluded'}">
                        <div class="gpu-item-header">
                            <span>${MarkdownRenderer.escapeHtml(g.name)}</span>
                            ${statusPill}
                        </div>
                        <div class="gpu-item-details">
                            <span class="gpu-pill">${MarkdownRenderer.escapeHtml(g.type || 'gpu')}</span>
                            <span class="gpu-pill">${MarkdownRenderer.escapeHtml((g.backend || 'none').toUpperCase())}</span>
                            <span class="gpu-pill">${vramGb}</span>
                        </div>
                    </div>
                `;
            });
            inventoryHtml += '</div>';
        }

        systemInfo.innerHTML = `
            <div class="chat-system-row">
                <span class="label">Primary GPU</span>
                <span class="value">
                    <span class="chat-gpu-badge ${badgeClass}">
                        <span class="gpu-dot"></span>
                        ${MarkdownRenderer.escapeHtml(hw.gpu_name || 'None')}
                    </span>
                </span>
            </div>
            ${hw.vram_total_mb > 0 ? `<div class="chat-system-row"><span class="label">VRAM Free</span><span class="value">${vramText}</span></div>` : ''}
            <div class="chat-system-row"><span class="label">Backend</span><span class="value">${backendLabel}</span></div>
            ${hw.cuda_driver_version ? `<div class="chat-system-row"><span class="label">CUDA Driver</span><span class="value">${hw.cuda_driver_version}</span></div>` : ''}
            <div class="chat-system-row"><span class="label">CPU Cores</span><span class="value">${hw.cpu_physical_cores} physical / ${hw.cpu_total_cores} total</span></div>
            <div class="chat-system-row"><span class="label">RAM</span><span class="value">${(hw.ram_available_mb / 1024).toFixed(1)} / ${(hw.ram_total_mb / 1024).toFixed(1)} GB</span></div>
            ${inventoryHtml}
        `;

        if (hw.backend_mismatch && systemWarning) {
            systemWarning.textContent = hw.backend_mismatch_msg;
            systemWarning.style.display = 'block';
        } else if (systemWarning) {
            systemWarning.style.display = 'none';
        }

        if (rebuildBtn) rebuildBtn.style.display = '';
        if (systemActions) {
            systemActions.style.display = (hw.backend_mismatch || hw.gpu_backend === 'none') ? 'flex' : 'none';
        }
        _hardwareLoaded = true;
        return true;
    } catch (err) {
        console.error('[Hive Chat] Hardware info failed:', err);
        _hardwareLoaded = false;
        systemInfo.innerHTML = '<div class="chat-system-loading">Hardware detection unavailable</div>';
        if (rebuildBtn) rebuildBtn.style.display = 'none';
        if (systemActions) systemActions.style.display = 'flex';
        return false;
    }
}

function updateGpuSteps(currentStep, stepState) {
    const steps = ['prerequisites', 'build', 'verify'];
    const ids = {
        prerequisites: 'gpuStepPrerequisites',
        build: 'gpuStepBuild',
        verify: 'gpuStepVerify',
    };
    const idx = steps.indexOf(currentStep);

    steps.forEach((step, i) => {
        const el = $(ids[step]);
        if (!el) return;
        el.classList.remove('active', 'done', 'error');
        if (i < idx) el.classList.add('done');
        else if (i === idx) el.classList.add(stepState);
    });

    $('gpuLine1')?.classList.toggle('done', idx > 0);
    $('gpuLine2')?.classList.toggle('done', idx > 1);
}

function openModal() { $('gpuRebuildModal')?.classList.add('visible'); }
function closeModal() { $('gpuRebuildModal')?.classList.remove('visible'); }

async function _showRebuildErrorUI(message) {
    const statusText = $('gpuModalStatus');
    const logEl = $('gpuModalLog');
    const logToggle = $('gpuLogToggle');
    const actions = $('gpuModalActions');
    const closeBtn = $('gpuModalClose');

    if (statusText) {
        statusText.textContent = message;
        statusText.className = 'gpu-modal-status-text error';
    }
    if (logToggle) logToggle.style.display = 'inline-block';
    if (closeBtn) closeBtn.style.display = 'inline-flex';

    try {
        const logRes = await fetch('/api/chat/gpu/rebuild/log');
        const logData = await logRes.json();
        if (logEl) logEl.textContent = logData.log || 'No build log available.';
    } catch {
        if (logEl) logEl.textContent = 'Could not load build_log.txt.';
    }

    if (actions) {
        actions.innerHTML = `
            <button type="button" class="gpu-modal-btn" id="gpuModalErrClose">Close</button>
            <button type="button" class="gpu-modal-btn danger" id="gpuModalRetry">↻ Retry</button>
        `;
        $('gpuModalErrClose')?.addEventListener('click', closeModal);
        $('gpuModalRetry')?.addEventListener('click', startGpuRebuildStream);
    }
}

async function startGpuRebuildStream() {
    const rebuildBtn = $('chatRebuildGPUBtn');
    const fill = $('gpuModalFill');
    const statusText = $('gpuModalStatus');
    const logEl = $('gpuModalLog');
    const logToggle = $('gpuLogToggle');
    const actions = $('gpuModalActions');
    const closeBtn = $('gpuModalClose');

    openModal();
    if (fill) fill.style.width = '0%';
    if (statusText) { statusText.textContent = 'Starting GPU acceleration build…'; statusText.className = 'gpu-modal-status-text'; }
    if (logEl) { logEl.textContent = ''; logEl.style.display = 'none'; }
    if (logToggle) logToggle.style.display = 'none';
    if (actions) actions.innerHTML = '';
    if (closeBtn) closeBtn.style.display = 'none';
    updateGpuSteps('prerequisites', 'active');

    if (rebuildBtn) rebuildBtn.disabled = true;
    let receivedTerminalEvent = false;

    try {
        const response = await fetch('/api/chat/gpu/rebuild/stream', { method: 'POST' });
        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            throw new Error(err.detail || `HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                let event;
                try { event = JSON.parse(line.slice(6)); } catch { continue; }

                if (fill) fill.style.width = `${event.progress || 0}%`;
                if (statusText) statusText.textContent = event.detail || '';

                if (event.step === 'prerequisites') updateGpuSteps('prerequisites', 'active');
                else if (event.step === 'build') updateGpuSteps('build', 'active');
                else if (event.step === 'verify') updateGpuSteps('verify', 'active');
                else if (event.step === 'done') updateGpuSteps('verify', 'done');
                else if (event.step === 'error') updateGpuSteps('build', 'error');

                if (event.status === 'done') {
                    receivedTerminalEvent = true;
                    if (statusText) statusText.className = 'gpu-modal-status-text success';
                    if (closeBtn) closeBtn.style.display = 'inline-flex';
                    if (actions) {
                        const btnText = event.restart_required ? 'Close (Restart Hive to apply)' : 'Done';
                        actions.innerHTML = `<button type="button" class="gpu-modal-btn success" id="gpuModalDoneBtn">${btnText}</button>`;
                        $('gpuModalDoneBtn')?.addEventListener('click', () => {
                            closeModal();
                            loadHardwareInfo(true);
                        });
                    }
                    showToast(event.detail || 'GPU rebuild complete!', 'success');
                } else if (event.status === 'error') {
                    receivedTerminalEvent = true;
                    await _showRebuildErrorUI(event.detail || 'GPU rebuild failed.');
                    showToast('GPU rebuild failed — inspect log', 'error');
                }
            }
        }

        if (!receivedTerminalEvent) {
            updateGpuSteps('build', 'error');
            await _showRebuildErrorUI('Build stream ended unexpectedly before completion.');
            showToast('GPU rebuild stream interrupted', 'error');
        }
    } catch (err) {
        updateGpuSteps('prerequisites', 'error');
        await _showRebuildErrorUI(`Build error: ${err.message}`);
        showToast(`GPU rebuild error: ${err.message}`, 'error');
    } finally {
        if (rebuildBtn) rebuildBtn.disabled = false;
    }
}

export function bindHardwareEvents() {
    $('chatRebuildGPUBtn')?.addEventListener('click', startGpuRebuildStream);
    $('chatRedetectBtn')?.addEventListener('click', async () => {
        const btn = $('chatRedetectBtn');
        if (!btn) return;
        btn.disabled = true;
        btn.innerHTML = '<div class="spinner" style="width:14px;height:14px;"></div> Detecting...';
        try {
            const ok = await loadHardwareInfo(true);
            showToast(ok ? 'Hardware re-detected' : 'Hardware detection unavailable', ok ? 'success' : 'error');
        } finally {
            btn.disabled = false;
            btn.innerHTML = '<i data-feather="search" style="width:14px;height:14px;"></i> Re-detect Hardware';
            renderIcons(btn.parentElement);
        }
    });
    $('gpuModalClose')?.addEventListener('click', closeModal);
    $('gpuLogToggle')?.addEventListener('click', () => {
        const log = $('gpuModalLog');
        const toggle = $('gpuLogToggle');
        if (!log || !toggle) return;
        const hidden = log.style.display === 'none';
        log.style.display = hidden ? 'block' : 'none';
        toggle.textContent = hidden ? '▾ Build Log' : '▸ Build Log';
    });
}
