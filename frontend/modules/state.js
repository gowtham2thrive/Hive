/**
 * state.js — Shared application state and DOM query helpers.
 */

export const $ = (id) => document.getElementById(id);

export const state = {
    activeView: 'discover',
    discover: {
        currentModelId: null,
        searchController: null,
        detailsController: null,
    },
    downloads: {
        ws: null,
        reconnectAttempts: 0,
        maxReconnectAttempts: 10,
        prevStatuses: {},
    },
    chat: {
        initialized: false,
        ws: null,
        conversations: [],
        currentConversationId: null,
        isStreaming: false,
        isModelLoaded: false,
        modelInfo: {},
        customModelPaths: [],
        settings: {
            temperature: 0.7,
        },
        reconnectAttempts: 0,
        maxReconnectAttempts: 10,
        inactivityTimeout: null,
        cancelTimeout: null,
        elapsedInterval: null,
        streamStartTime: 0,
    },
};

export const dom = {
    navDiscover: $('nav-discover'),
    navDownloads: $('nav-downloads'),
    navChat: $('nav-chat'),
    viewDiscover: $('view-discover'),
    viewDownloads: $('view-downloads'),
    viewChat: $('view-chat'),
    downloadBadge: $('download-badge'),
};
