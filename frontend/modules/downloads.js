/**
 * downloads.js — Event-driven download progress WebSocket, speed/ETA rendering,
 * pause/resume/cancel/delete actions, and save-directory configuration.
 */

import { $, dom, state } from './state.js';
import { formatBytes, formatEta, renderIcons, showToast } from './ui.js';

function createDownloadCard(compositeKey, info) {
    const filename = compositeKey.split('/').pop();
    const repoId = info.repo_id;
    const relFilename = compositeKey.startsWith(repoId + '/')
        ? compositeKey.slice(repoId.length + 1)
        : filename;

    const card = document.createElement('div');
    card.className = 'download-card';
    card.dataset.filename = relFilename;
    card.dataset.repo = repoId;
    card.dataset.composite = compositeKey;

    const header = document.createElement('div');
    header.className = 'download-header';

    const fnameSpan = document.createElement('span');
    fnameSpan.className = 'download-filename';
    fnameSpan.textContent = relFilename;

    const repoSpan = document.createElement('span');
    repoSpan.className = 'download-repo';
    repoSpan.style.cssText = 'font-size:0.75rem;color:var(--text-secondary);margin-left:8px;';
    repoSpan.textContent = repoId;
    fnameSpan.appendChild(repoSpan);

    const actions = document.createElement('div');
    actions.className = 'download-actions';

    const makeBtn = (cls, title, iconName, handler) => {
        const b = document.createElement('button');
        b.className = `action-btn ${cls}`;
        b.title = title;
        b.style.display = 'none';
        b.innerHTML = `<i data-feather="${iconName}"></i>`;
        b.addEventListener('click', () => handler(b));
        return b;
    };

    actions.appendChild(makeBtn('folder-btn', 'Show in Folder', 'folder', () => openFolder(relFilename, repoId)));
    actions.appendChild(makeBtn('resume-btn', 'Resume Download', 'play', () => resumeDownload(relFilename, repoId)));
    actions.appendChild(makeBtn('pause-btn', 'Pause Download', 'pause', () => pauseDownload(relFilename, repoId)));
    actions.appendChild(makeBtn('cancel-btn', 'Cancel Download', 'x', () => cancelDownload(relFilename, repoId)));
    actions.appendChild(makeBtn('delete-btn', 'Delete File', 'trash-2', (btn) => deleteFile(relFilename, repoId, btn)));
    actions.appendChild(makeBtn('dismiss-btn', 'Dismiss', 'x-circle', () => dismissFile(relFilename, repoId)));

    header.appendChild(fnameSpan);
    header.appendChild(actions);

    const statusDiv = document.createElement('div');
    statusDiv.className = 'download-status';
    statusDiv.setAttribute('data-status', '');

    const progressContainer = document.createElement('div');
    progressContainer.className = 'progress-bar-container';
    const progressBar = document.createElement('div');
    progressBar.className = 'progress-bar';
    progressBar.setAttribute('data-progress', '');
    progressContainer.appendChild(progressBar);

    const stats = document.createElement('div');
    stats.className = 'download-stats';
    const completedSpan = document.createElement('span');
    completedSpan.setAttribute('data-completed', '');
    completedSpan.textContent = '0 B';
    const totalSpan = document.createElement('span');
    totalSpan.setAttribute('data-total', '');
    totalSpan.textContent = 'Unknown';
    stats.appendChild(completedSpan);
    stats.appendChild(totalSpan);

    const speedDiv = document.createElement('div');
    speedDiv.className = 'download-speed-meta';
    speedDiv.setAttribute('data-speed', '');
    speedDiv.style.display = 'none';

    card.appendChild(header);
    card.appendChild(statusDiv);
    card.appendChild(progressContainer);
    card.appendChild(stats);
    card.appendChild(speedDiv);

    renderIcons(card);
    return card;
}

async function postJson(url, body) {
    return fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
}

async function postJsonAction(url, body, errorLabel) {
    try {
        const res = await postJson(url, body);
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            showToast(data.detail || errorLabel, 'error');
            return false;
        }
        return true;
    } catch {
        showToast(errorLabel, 'error');
        return false;
    }
}

async function cancelDownload(filename, repoId) {
    await postJsonAction('/api/cancel', { filename, repo_id: repoId }, 'Failed to cancel download');
}

async function pauseDownload(filename, repoId) {
    await postJsonAction('/api/pause', { filename, repo_id: repoId }, 'Failed to pause download');
}

async function resumeDownload(filename, repoId) {
    await postJsonAction('/api/download', { repo_id: repoId, filename }, 'Failed to resume download');
}

async function openFolder(filename, repoId) {
    await postJsonAction('/api/open_folder', { filename, repo_id: repoId }, 'Failed to open folder');
}

async function deleteFile(filename, repoId, btn) {
    if (!confirm(`Are you sure you want to delete ${filename}?`)) return;
    if (btn) btn.innerHTML = '<div class="spinner" style="width:14px;height:14px;display:inline-block"></div>';
    try {
        const res = await postJson('/api/delete', { filename, repo_id: repoId });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || 'Failed to delete');
        }
        const card = document.querySelector(`.download-card[data-composite="${CSS.escape(`${repoId}/${filename}`)}"]`);
        if (card) card.remove();
        window.dispatchEvent(new CustomEvent('hive:models-changed'));
        showToast(`Deleted ${filename}`, 'info');
    } catch (err) {
        if (btn) {
            btn.innerHTML = '<i data-feather="trash-2"></i>';
            renderIcons(btn.parentElement);
        }
        showToast(err.message || 'Failed to delete file', 'error');
    }
}

async function dismissFile(filename, repoId) {
    const ok = await postJsonAction('/api/dismiss', { filename, repo_id: repoId }, 'Failed to dismiss entry');
    if (ok) {
        const card = document.querySelector(`.download-card[data-composite="${CSS.escape(`${repoId}/${filename}`)}"]`);
        if (card) card.remove();
    }
}

function updateDownloadsUI(activeDownloads) {
    const downloadsContainer = $('downloadsContainer');
    if (!downloadsContainer) return;

    const compositeKeys = Object.keys(activeDownloads);
    const prevStatuses = state.downloads.prevStatuses;

    if (compositeKeys.length === 0) {
        const hadCompleted = Object.values(prevStatuses).includes('completed');
        Object.keys(prevStatuses).forEach((k) => delete prevStatuses[k]);
        downloadsContainer.innerHTML = "<div class='empty-downloads'>No local models or active downloads.</div>";
        dom.downloadBadge?.classList.add('hidden');
        if (hadCompleted) window.dispatchEvent(new CustomEvent('hive:models-changed'));
        return;
    }

    let activeCount = 0;
    compositeKeys.forEach((key) => {
        const st = activeDownloads[key].status;
        if (['queued', 'starting', 'downloading', 'paused'].includes(st) || st.startsWith('reconnecting')) {
            activeCount++;
        }
    });

    if (dom.downloadBadge) {
        if (activeCount > 0) {
            dom.downloadBadge.textContent = String(activeCount);
            dom.downloadBadge.classList.remove('hidden');
        } else {
            dom.downloadBadge.classList.add('hidden');
        }
    }

    Array.from(downloadsContainer.children).forEach((el) => {
        if (el.classList.contains('empty-downloads')) {
            el.remove();
            return;
        }
        const key = el.dataset.composite;
        if (key && !activeDownloads[key]) el.remove();
    });

    let modelsChanged = false;
    for (const oldKey of Object.keys(prevStatuses)) {
        if (!activeDownloads[oldKey]) {
            if (prevStatuses[oldKey] === 'completed') modelsChanged = true;
            delete prevStatuses[oldKey];
        }
    }

    for (const [compositeKey, info] of Object.entries(activeDownloads)) {
        const prev = prevStatuses[compositeKey];
        const curr = info.status || '';
        if (curr === 'completed' && prev && prev !== 'completed') {
            modelsChanged = true;
        }
        prevStatuses[compositeKey] = curr;
        let card = downloadsContainer.querySelector(`.download-card[data-composite="${CSS.escape(compositeKey)}"]`);
        if (!card) {
            card = createDownloadCard(compositeKey, info);
            downloadsContainer.prepend(card);
        }

        const statusEl = card.querySelector('[data-status]');
        const progressEl = card.querySelector('[data-progress]');
        const completedEl = card.querySelector('[data-completed]');
        const totalEl = card.querySelector('[data-total]');
        const speedEl = card.querySelector('[data-speed]');
        const cancelBtn = card.querySelector('.cancel-btn');
        const pauseBtn = card.querySelector('.pause-btn');
        const resumeBtn = card.querySelector('.resume-btn');
        const folderBtn = card.querySelector('.folder-btn');
        const deleteBtn = card.querySelector('.delete-btn');
        const dismissBtn = card.querySelector('.dismiss-btn');

        const st = info.status || '';
        statusEl.textContent = st.charAt(0).toUpperCase() + st.slice(1);

        card.classList.toggle('completed', st === 'completed');
        card.classList.toggle('canceled', st === 'canceled');
        card.classList.toggle('paused', st === 'paused');
        card.classList.toggle('error', st.startsWith('error'));

        const setVis = (el, show) => { if (el) el.style.display = show ? 'flex' : 'none'; };
        setVis(pauseBtn, ['queued', 'starting', 'downloading'].includes(st) || st.startsWith('reconnecting'));
        setVis(resumeBtn, st === 'paused');
        setVis(cancelBtn, ['queued', 'starting', 'downloading', 'paused'].includes(st) || st.startsWith('reconnecting'));
        setVis(folderBtn, st === 'completed');
        setVis(deleteBtn, st === 'completed');
        setVis(dismissBtn, st === 'canceled' || st.startsWith('error'));

        const percent = st === 'completed'
            ? 100
            : info.total > 0
                ? Math.min(100, (info.completed / info.total) * 100)
                : 0;
        progressEl.style.width = `${percent}%`;
        completedEl.textContent = formatBytes(info.completed);
        totalEl.textContent = info.total > 0 ? formatBytes(info.total) : (st === 'paused' ? 'Partial (resumable)' : 'Unknown');

        if (speedEl) {
            if (st === 'downloading' && info.speed_bps > 0) {
                const etaStr = formatEta(info.eta_sec);
                speedEl.textContent = etaStr
                    ? `${formatBytes(info.speed_bps)}/s • ${etaStr} remaining`
                    : `${formatBytes(info.speed_bps)}/s`;
                speedEl.style.display = 'block';
            } else {
                speedEl.style.display = 'none';
            }
        }
    }
    if (modelsChanged) {
        window.dispatchEvent(new CustomEvent('hive:models-changed'));
    }
}

function connectProgressWebSocket() {
    if (
        state.downloads.ws &&
        (state.downloads.ws.readyState === WebSocket.OPEN ||
            state.downloads.ws.readyState === WebSocket.CONNECTING)
    ) {
        return;
    }
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${protocol}//${window.location.host}/ws/progress`);
    state.downloads.ws = ws;

    ws.onopen = () => { state.downloads.reconnectAttempts = 0; };
    ws.onmessage = (event) => {
        try {
            updateDownloadsUI(JSON.parse(event.data));
        } catch {}
    };
    ws.onclose = () => {
        if (state.downloads.reconnectAttempts < state.downloads.maxReconnectAttempts) {
            const delay = Math.min(1000 * Math.pow(2, state.downloads.reconnectAttempts), 10000);
            state.downloads.reconnectAttempts++;
            setTimeout(connectProgressWebSocket, delay);
        }
    };
}

export function initDownloads() {
    const downloadPathInput = $('downloadPathInput');
    const btnBrowsePath = $('btnBrowsePath');
    const btnSavePath = $('btnSavePath');

    fetch('/api/config')
        .then((r) => r.json())
        .then((data) => {
            if (data.models_dir && downloadPathInput) downloadPathInput.value = data.models_dir;
        })
        .catch(() => {});

    if (btnBrowsePath) {
        btnBrowsePath.addEventListener('click', async () => {
            btnBrowsePath.disabled = true;
            btnBrowsePath.innerHTML = '<div class="spinner" style="width:14px;height:14px;"></div>';
            try {
                const res = await fetch('/api/choose_directory');
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    showToast(data.detail || 'Failed to open directory chooser', 'error');
                } else if (data.directory && downloadPathInput) {
                    downloadPathInput.value = data.directory;
                }
            } catch {
                showToast('Failed to open directory chooser', 'error');
            }
            btnBrowsePath.innerHTML = '<i data-feather="folder"></i>';
            renderIcons(btnBrowsePath.parentElement);
            btnBrowsePath.disabled = false;
        });
    }

    if (btnSavePath) {
        btnSavePath.addEventListener('click', async () => {
            const newPath = (downloadPathInput?.value || '').trim();
            if (!newPath) return;

            btnSavePath.textContent = 'Saving...';
            btnSavePath.disabled = true;
            try {
                const res = await postJson('/api/config', { models_dir: newPath });
                if (res.ok) {
                    btnSavePath.textContent = 'Saved!';
                    btnSavePath.style.background = 'var(--success, #10b981)';
                    window.dispatchEvent(new CustomEvent('hive:models-changed'));
                } else {
                    const err = await res.json().catch(() => ({}));
                    btnSavePath.textContent = 'Failed';
                    btnSavePath.style.background = 'var(--error, #ef4444)';
                    if (err.detail) showToast(err.detail, 'error');
                }
            } catch {
                btnSavePath.textContent = 'Failed';
                btnSavePath.style.background = 'var(--error, #ef4444)';
            }
            setTimeout(() => {
                btnSavePath.textContent = 'Save';
                btnSavePath.style.background = '';
                btnSavePath.disabled = false;
            }, 2000);
        });
    }

    connectProgressWebSocket();
}
