/**
 * discover.js — Hugging Face GGUF search, AbortController race protection,
 * file quantization/size/hardware-fit pills, and download initiation.
 */

import { $, state } from './state.js';
import { formatBytes, formatNumber, renderIcons, showToast } from './ui.js';

const FIT_LABELS = {
    fits_gpu: 'Fits GPU',
    partial_gpu: 'Partial GPU',
    cpu_only: 'CPU Only',
    exceeds_ram: 'Exceeds RAM',
};

function encodeRepoPath(repoId) {
    return repoId.split('/').map(encodeURIComponent).join('/');
}

export function initDiscover() {
    const searchInput = $('searchInput');
    const searchResults = $('searchResults');
    const searchLoading = $('searchLoading');
    const emptyState = $('emptyState');
    const modelDetails = $('modelDetails');
    const modelTitle = $('modelTitle');
    const modelMeta = $('modelMeta');
    const fileList = $('fileList');
    const filesLoading = $('filesLoading');

    if (!searchInput) return;

    let searchTimeout = null;

    searchInput.addEventListener('input', (e) => {
        clearTimeout(searchTimeout);
        searchTimeout = setTimeout(() => performSearch(e.target.value), 450);
    });

    searchInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
            clearTimeout(searchTimeout);
            performSearch(searchInput.value);
        }
    });

    async function performSearch(rawQuery) {
        const query = rawQuery.trim();
        if (state.discover.searchController) {
            state.discover.searchController.abort();
        }
        if (!query) {
            searchResults.innerHTML = '';
            searchLoading.classList.add('hidden');
            return;
        }

        const controller = new AbortController();
        state.discover.searchController = controller;
        searchResults.innerHTML = '';
        searchLoading.classList.remove('hidden');

        try {
            const res = await fetch(`/api/search?q=${encodeURIComponent(query)}`, {
                signal: controller.signal,
            });
            const models = await res.json().catch(() => null);
            if (controller.signal.aborted) return;

            searchLoading.classList.add('hidden');

            if (!res.ok || !Array.isArray(models)) {
                const errorLi = document.createElement('li');
                errorLi.style.cssText = 'padding:1rem;color:var(--error);font-size:0.85rem';
                errorLi.textContent = `Error: ${models?.detail || `Search failed (${res.status})`}`;
                searchResults.appendChild(errorLi);
                return;
            }

            if (models.length === 0) {
                searchResults.innerHTML = "<li style='padding:1rem;color:var(--text-secondary);font-size:0.85rem'>No models found.</li>";
                return;
            }

            const frag = document.createDocumentFragment();
            models.forEach((model) => {
                const li = document.createElement('li');
                li.className = 'model-item';
                if (model.id === state.discover.currentModelId) li.classList.add('active');

                const titleDiv = document.createElement('div');
                titleDiv.className = 'model-item-title';
                titleDiv.textContent = model.id;

                const statsDiv = document.createElement('div');
                statsDiv.className = 'model-item-stats';
                statsDiv.innerHTML = `
                    <span><i data-feather="download"></i>${formatNumber(model.downloads)}</span>
                    <span><i data-feather="heart"></i>${formatNumber(model.likes)}</span>
                `;

                li.appendChild(titleDiv);
                li.appendChild(statsDiv);
                li.addEventListener('click', () => {
                    searchResults.querySelectorAll('.model-item').forEach((el) => el.classList.remove('active'));
                    li.classList.add('active');
                    loadModelDetails(model);
                });
                frag.appendChild(li);
            });

            searchResults.appendChild(frag);
            renderIcons(searchResults);
        } catch (err) {
            if (err.name === 'AbortError') return;
            searchLoading.classList.add('hidden');
            const errorLi = document.createElement('li');
            errorLi.style.cssText = 'padding:1rem;color:var(--error);font-size:0.85rem';
            errorLi.textContent = `Error: ${err.message}`;
            searchResults.appendChild(errorLi);
        }
    }

    async function loadModelDetails(modelInfo) {
        if (state.discover.detailsController) {
            state.discover.detailsController.abort();
        }
        const controller = new AbortController();
        state.discover.detailsController = controller;
        state.discover.currentModelId = modelInfo.id;

        emptyState.classList.add('hidden');
        modelDetails.classList.remove('hidden');
        modelTitle.textContent = modelInfo.id;

        modelMeta.innerHTML = '';
        const authorSpan = document.createElement('span');
        authorSpan.innerHTML = '<i data-feather="user" style="width:14px;height:14px;vertical-align:-2px;margin-right:4px;"></i>';
        authorSpan.appendChild(document.createTextNode(modelInfo.author || 'Unknown'));
        const dlSpan = document.createElement('span');
        dlSpan.innerHTML = '<i data-feather="download" style="width:14px;height:14px;vertical-align:-2px;margin-right:4px;"></i>';
        dlSpan.appendChild(document.createTextNode(formatNumber(modelInfo.downloads)));
        modelMeta.appendChild(authorSpan);
        modelMeta.appendChild(dlSpan);
        renderIcons(modelMeta);

        fileList.innerHTML = '';
        filesLoading.classList.remove('hidden');

        try {
            const res = await fetch(`/api/model/${encodeRepoPath(modelInfo.id)}`, {
                signal: controller.signal,
            });
            const data = await res.json().catch(() => ({}));
            if (controller.signal.aborted) return;

            filesLoading.classList.add('hidden');
            if (!res.ok) {
                throw new Error(data.detail || `Failed to fetch model details (${res.status})`);
            }

            const details = Array.isArray(data.file_details) && data.file_details.length > 0
                ? data.file_details
                : (data.files || []).map((filename) => ({ filename }));

            if (details.length === 0) {
                fileList.innerHTML = "<li class='file-item' style='justify-content:center;color:var(--text-secondary);'>No GGUF files found.</li>";
                return;
            }

            const frag = document.createDocumentFragment();
            details.forEach((entry) => {
                const li = document.createElement('li');
                li.className = 'file-item';

                const nameDiv = document.createElement('div');
                nameDiv.className = 'file-name';
                nameDiv.textContent = entry.filename;

                const metaDiv = document.createElement('div');
                metaDiv.className = 'file-item-meta';

                if (entry.quant) {
                    const qBadge = document.createElement('span');
                    qBadge.className = 'file-badge quant';
                    qBadge.textContent = entry.quant;
                    metaDiv.appendChild(qBadge);
                }
                if (entry.size_bytes) {
                    const sBadge = document.createElement('span');
                    sBadge.className = 'file-badge';
                    sBadge.textContent = formatBytes(entry.size_bytes);
                    metaDiv.appendChild(sBadge);
                }
                if (entry.fit && FIT_LABELS[entry.fit]) {
                    const fBadge = document.createElement('span');
                    fBadge.className = `file-badge fit-${entry.fit}`;
                    fBadge.textContent = FIT_LABELS[entry.fit];
                    metaDiv.appendChild(fBadge);
                }

                const btn = document.createElement('button');
                btn.className = 'download-btn';
                btn.innerHTML = '<i data-feather="download-cloud"></i> Download';
                btn.addEventListener('click', () => handleDownloadClick(entry.filename, btn));

                li.appendChild(nameDiv);
                li.appendChild(metaDiv);
                li.appendChild(btn);
                frag.appendChild(li);
            });

            fileList.appendChild(frag);
            renderIcons(fileList);
        } catch (err) {
            if (err.name === 'AbortError') return;
            filesLoading.classList.add('hidden');
            const errorLi = document.createElement('li');
            errorLi.className = 'file-item';
            errorLi.style.color = 'var(--error)';
            errorLi.textContent = `Error: ${err.message}`;
            fileList.appendChild(errorLi);
        }
    }

    async function handleDownloadClick(filename, btn) {
        if (!state.discover.currentModelId) return;
        const origHtml = btn.innerHTML;
        btn.disabled = true;
        try {
            const res = await fetch('/api/download', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    repo_id: state.discover.currentModelId,
                    filename,
                }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                throw new Error(data.detail || `Download failed (${res.status})`);
            }
            showToast(data.message || `Downloading ${filename}`, 'success');
        } catch (err) {
            showToast(`Failed to start download: ${err.message}`, 'error');
        } finally {
            setTimeout(() => {
                btn.innerHTML = origHtml;
                btn.disabled = false;
            }, 600);
        }
    }
}
