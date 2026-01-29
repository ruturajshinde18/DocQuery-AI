/* ============================================
   RAG Answering Engine - JavaScript
   Vanilla JS for all interactions
   ============================================ */

// API Base URL
const API_BASE = '/api';

// DOM Elements
const elements = {
    tabBtns: document.querySelectorAll('.tab-btn'),
    tabPanels: document.querySelectorAll('.tab-panel'),
    alertContainer: document.getElementById('alert-container'),

    // Chat
    messagesContainer: document.getElementById('messages'),
    chatInput: document.getElementById('chat-input'),
    sendBtn: document.getElementById('send-btn'),
    emptyState: document.getElementById('empty-state'),

    // Upload
    uploadZone: document.getElementById('upload-zone'),
    fileInput: document.getElementById('file-input'),
    progressContainer: document.getElementById('progress-container'),
    progressFill: document.getElementById('progress-fill'),
    progressText: document.getElementById('progress-text'),

    // Documents
    documentGrid: document.getElementById('document-grid'),
    docCount: document.getElementById('doc-count'),
    docsEmpty: document.getElementById('docs-empty'),
};

// ============ Tab Navigation ============

elements.tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tabId = btn.dataset.tab;

        // Update button states
        elements.tabBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        // Update panel visibility
        elements.tabPanels.forEach(panel => panel.classList.remove('active'));
        document.getElementById(`${tabId}-tab`).classList.add('active');

        // Refresh documents when switching to documents tab
        if (tabId === 'documents') {
            loadDocuments();
        }
    });
});

// ============ Alerts ============

function showAlert(type, message) {
    const alert = document.createElement('div');
    alert.className = `alert alert-${type}`;
    alert.textContent = message;
    elements.alertContainer.appendChild(alert);

    setTimeout(() => {
        alert.remove();
    }, 5000);
}

// ============ Chat Functionality ============

// Auto-resize textarea
elements.chatInput.addEventListener('input', () => {
    elements.chatInput.style.height = 'auto';
    elements.chatInput.style.height = Math.min(elements.chatInput.scrollHeight, 120) + 'px';
    elements.sendBtn.disabled = !elements.chatInput.value.trim();
});

// Send on Enter (without Shift)
elements.chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!elements.sendBtn.disabled) {
            sendMessage();
        }
    }
});

elements.sendBtn.addEventListener('click', sendMessage);

async function sendMessage() {
    const query = elements.chatInput.value.trim();
    if (!query) return;

    // Clear input
    elements.chatInput.value = '';
    elements.chatInput.style.height = 'auto';
    elements.sendBtn.disabled = true;

    // Hide empty state
    if (elements.emptyState) {
        elements.emptyState.style.display = 'none';
    }

    // Add user message
    addMessage('user', query);

    // Add loading indicator
    const loadingEl = addLoadingMessage();

    try {
        const response = await fetch(`${API_BASE}/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query }),
        });

        const data = await response.json();

        // Remove loading indicator
        loadingEl.remove();

        if (!response.ok) {
            throw new Error(data.detail || 'Query failed');
        }

        // Add assistant message
        addMessage('assistant', data.answer, data.sources, data.has_sufficient_context);

    } catch (error) {
        loadingEl.remove();
        addMessage('assistant', `Error: ${error.message}`, [], false);
    }
}

function addMessage(role, content, sources = [], hasSufficientContext = true) {
    const messageEl = document.createElement('div');
    messageEl.className = `message ${role}`;

    let html = `<div class="message-content">${escapeHtml(content)}</div>`;

    if (sources && sources.length > 0) {
        html += `
            <div class="message-sources">
                <p class="sources-title">Sources</p>
                ${sources.map(s => `
                    <div class="source-item">
                        <span class="source-name">${escapeHtml(s.document_name)}</span>
                        ${s.page_number ? `<span class="source-score"> · Page ${s.page_number}</span>` : ''}
                        <span class="source-score"> · ${Math.round(s.relevance_score * 100)}% match</span>
                    </div>
                `).join('')}
            </div>
        `;
    }

    messageEl.innerHTML = html;
    elements.messagesContainer.appendChild(messageEl);

    // Scroll to bottom
    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
}

function addLoadingMessage() {
    const messageEl = document.createElement('div');
    messageEl.className = 'message assistant';
    messageEl.innerHTML = `
        <div class="loading-dots">
            <span></span>
            <span></span>
            <span></span>
        </div>
    `;
    elements.messagesContainer.appendChild(messageEl);
    elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
    return messageEl;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ============ Upload Functionality ============

// Drag and drop
elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('dragging');
});

elements.uploadZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('dragging');
});

elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('dragging');
    const files = Array.from(e.dataTransfer.files);
    handleFiles(files);
});

// Click to upload
elements.uploadZone.addEventListener('click', () => {
    elements.fileInput.click();
});

elements.fileInput.addEventListener('change', (e) => {
    const files = Array.from(e.target.files);
    handleFiles(files);
    e.target.value = ''; // Reset input
});

async function handleFiles(files) {
    const validExtensions = ['.pdf', '.docx', '.doc'];
    const validFiles = files.filter(f =>
        validExtensions.some(ext => f.name.toLowerCase().endsWith(ext))
    );

    if (validFiles.length === 0) {
        showAlert('error', 'Please upload PDF or Word files only');
        return;
    }

    for (const file of validFiles) {
        await uploadFile(file);
    }
}

async function uploadFile(file) {
    elements.progressContainer.style.display = 'block';
    elements.progressFill.style.width = '0%';
    elements.progressText.textContent = `Uploading ${file.name}...`;

    // Simulate progress
    let progress = 0;
    const progressInterval = setInterval(() => {
        progress = Math.min(progress + 10, 90);
        elements.progressFill.style.width = progress + '%';
    }, 200);

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_BASE}/documents/upload`, {
            method: 'POST',
            body: formData,
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Upload failed');
        }

        const data = await response.json();

        elements.progressFill.style.width = '100%';
        elements.progressText.textContent = 'Upload complete!';

        showAlert('success', `Successfully uploaded "${file.name}"`);

        setTimeout(() => {
            elements.progressContainer.style.display = 'none';
            elements.progressFill.style.width = '0%';
        }, 1500);

    } catch (error) {
        clearInterval(progressInterval);
        elements.progressContainer.style.display = 'none';
        showAlert('error', error.message);
    }
}

// ============ Documents Functionality ============

async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);
        const data = await response.json();

        renderDocuments(data.documents);

    } catch (error) {
        console.error('Failed to load documents:', error);
    }
}

function renderDocuments(documents) {
    elements.docCount.textContent = `(${documents.length})`;

    if (documents.length === 0) {
        elements.documentGrid.innerHTML = `
            <div class="empty-state">
                <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                    <path d="M7 21h10a2 2 0 002-2V9.414a1 1 0 00-.293-.707l-5.414-5.414A1 1 0 0012.586 3H7a2 2 0 00-2 2v14a2 2 0 002 2z"/>
                </svg>
                <p>No documents uploaded yet</p>
            </div>
        `;
        return;
    }

    elements.documentGrid.innerHTML = documents.map(doc => `
        <div class="document-card" data-id="${doc.id}">
            <div class="document-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/>
                    <polyline points="14,2 14,8 20,8"/>
                    <line x1="16" y1="13" x2="8" y2="13"/>
                    <line x1="16" y1="17" x2="8" y2="17"/>
                </svg>
            </div>
            <h3 class="document-name">${escapeHtml(doc.filename)}</h3>
            <div class="document-meta">
                <span>${doc.num_chunks} chunks</span>
                <span>${formatBytes(doc.file_size_bytes)}</span>
                <span>${formatDate(doc.upload_time)}</span>
            </div>
            <div class="document-actions">
                <button class="btn-delete" onclick="deleteDocument('${doc.id}')">Delete</button>
            </div>
        </div>
    `).join('');
}

async function deleteDocument(docId) {
    if (!confirm('Are you sure you want to delete this document?')) return;

    try {
        const response = await fetch(`${API_BASE}/documents/${docId}`, {
            method: 'DELETE',
        });

        if (response.ok) {
            showAlert('success', 'Document deleted successfully');
            loadDocuments();
        } else {
            throw new Error('Delete failed');
        }

    } catch (error) {
        showAlert('error', 'Failed to delete document');
    }
}

// ============ Utilities ============

function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function formatDate(dateString) {
    const date = new Date(dateString);
    return date.toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
    });
}

// ============ Initialize ============

// Load documents on page load
loadDocuments();
