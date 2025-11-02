// NVR Dashboard JavaScript

class NVRDashboard {
    constructor() {
        this.ws = null;
        this.cameras = new Map();
        this.events = [];
        this.currentView = 'cameras';
        this.gridSize = '4x4';

        this.init();
    }

    init() {
        this.setupWebSocket();
        this.setupEventListeners();
        this.loadCameras();
        this.loadEvents();
        this.startStatsPolling();
    }

    setupWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;

        this.ws = new WebSocket(wsUrl);

        this.ws.onopen = () => {
            console.log('WebSocket connected');
            this.updateSystemStatus('online');
        };

        this.ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            this.handleWebSocketMessage(data);
        };

        this.ws.onerror = (error) => {
            console.error('WebSocket error:', error);
            this.updateSystemStatus('error');
        };

        this.ws.onclose = () => {
            console.log('WebSocket disconnected');
            this.updateSystemStatus('offline');
            // Reconnect after 3 seconds
            setTimeout(() => this.setupWebSocket(), 3000);
        };
    }

    handleWebSocketMessage(data) {
        switch(data.type) {
            case 'camera_frame':
                this.updateCameraFrame(data.camera_id, data.frame);
                break;
            case 'event':
                this.handleNewEvent(data.event);
                break;
            case 'camera_status':
                this.updateCameraStatus(data.camera_id, data.status);
                break;
            case 'stats':
                this.updateStats(data.stats);
                break;
        }
    }

    setupEventListeners() {
        // Navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.addEventListener('click', (e) => {
                const view = e.currentTarget.dataset.view;
                this.switchView(view);
            });
        });

        // Grid size
        document.getElementById('gridSize').addEventListener('change', (e) => {
            this.changeGridSize(e.target.value);
        });

        // Fullscreen
        document.getElementById('fullscreenBtn').addEventListener('click', () => {
            this.toggleFullscreen();
        });

        // Logout
        document.getElementById('logoutBtn').addEventListener('click', () => {
            this.logout();
        });

        // Event filters
        document.getElementById('eventTypeFilter')?.addEventListener('change', (e) => {
            this.filterEvents(e.target.value);
        });

        // Toast close
        document.querySelector('.toast-close')?.addEventListener('click', () => {
            this.hideNotification();
        });
    }

    async loadCameras() {
        try {
            const response = await fetch('/api/cameras');
            const cameras = await response.json();

            cameras.forEach(camera => {
                this.cameras.set(camera.id, camera);
            });

            this.renderCameraGrid();
        } catch (error) {
            console.error('Failed to load cameras:', error);
        }
    }

    renderCameraGrid() {
        const grid = document.getElementById('cameraGrid');
        grid.innerHTML = '';

        this.cameras.forEach(camera => {
            const tile = document.createElement('div');
            tile.className = 'camera-tile';
            tile.dataset.cameraId = camera.id;

            tile.innerHTML = `
                <img id="camera-${camera.id}"
                     src="/api/camera/${camera.id}/snapshot"
                     alt="${camera.name}"
                     onerror="this.src='data:image/svg+xml,%3Csvg xmlns=\\'http://www.w3.org/2000/svg\\'%3E%3Crect fill=\\'%23334155\\' width=\\'100%25\\' height=\\'100%25\\'/%3E%3C/svg%3E'">
                <div class="camera-overlay">
                    <div class="camera-name">${camera.name}</div>
                    <div class="camera-status ${camera.status}" id="status-${camera.id}">
                        ${camera.status}
                    </div>
                </div>
            `;

            tile.addEventListener('click', () => {
                this.openCameraFullView(camera.id);
            });

            grid.appendChild(tile);
        });

        this.updateCameraCount();
    }

    updateCameraFrame(cameraId, frameData) {
        const img = document.getElementById(`camera-${cameraId}`);
        if (img) {
            img.src = `data:image/jpeg;base64,${frameData}`;
        }
    }

    updateCameraStatus(cameraId, status) {
        const statusEl = document.getElementById(`status-${cameraId}`);
        if (statusEl) {
            statusEl.textContent = status;
            statusEl.className = `camera-status ${status}`;
        }

        const camera = this.cameras.get(cameraId);
        if (camera) {
            camera.status = status;
        }
    }

    async loadEvents() {
        try {
            const response = await fetch('/api/events?limit=50');
            this.events = await response.json();
            this.renderEvents();
            this.updateEventsBadge();
        } catch (error) {
            console.error('Failed to load events:', error);
        }
    }

    renderEvents() {
        const container = document.getElementById('eventsList');
        if (!container) return;

        container.innerHTML = '';

        this.events.forEach(event => {
            const card = document.createElement('div');
            card.className = `event-card ${event.event_type}`;

            const eventDate = new Date(event.timestamp).toLocaleString('ru-RU');
            const camera = this.cameras.get(event.camera_id);

            card.innerHTML = `
                <div class="event-thumbnail">
                    <img src="/api/event/${event.id}/thumbnail" alt="Event">
                </div>
                <div class="event-details">
                    <div class="event-title">${this.formatEventType(event.event_type)}</div>
                    <div class="event-meta">
                        <span>📹 ${camera?.name || event.camera_id}</span> •
                        <span>🕒 ${eventDate}</span> •
                        <span>Уверенность: ${(event.confidence * 100).toFixed(0)}%</span>
                    </div>
                    ${event.metadata?.description ? `<p>${event.metadata.description}</p>` : ''}
                    <div class="event-actions">
                        <button class="btn-secondary" onclick="dashboard.viewEvent('${event.id}')">
                            Просмотр
                        </button>
                        <button class="btn-secondary" onclick="dashboard.acknowledgeEvent('${event.id}')">
                            Подтвердить
                        </button>
                    </div>
                </div>
            `;

            container.appendChild(card);
        });
    }

    handleNewEvent(event) {
        this.events.unshift(event);

        // Show notification
        this.showNotification(
            this.formatEventType(event.event_type),
            `Камера: ${this.cameras.get(event.camera_id)?.name || event.camera_id}`
        );

        // Update badge
        this.updateEventsBadge();

        // Re-render if on events view
        if (this.currentView === 'events') {
            this.renderEvents();
        }
    }

    showNotification(title, body) {
        const toast = document.getElementById('notificationToast');
        const toastTitle = document.getElementById('toastTitle');
        const toastBody = document.getElementById('toastBody');

        toastTitle.textContent = title;
        toastBody.textContent = body;

        toast.classList.add('show');

        // Auto hide after 5 seconds
        setTimeout(() => {
            this.hideNotification();
        }, 5000);
    }

    hideNotification() {
        document.getElementById('notificationToast').classList.remove('show');
    }

    formatEventType(type) {
        const types = {
            'fall_detected': '🚨 Обнаружено падение',
            'person_detected': '👤 Обнаружен человек',
            'motion_detected': '🔄 Обнаружено движение',
            'intrusion': '⚠️ Вторжение',
            'camera_offline': '📹 Камера оффлайн',
        };
        return types[type] || type;
    }

    async viewEvent(eventId) {
        window.open(`/event/${eventId}`, '_blank');
    }

    async acknowledgeEvent(eventId) {
        try {
            await fetch(`/api/event/${eventId}/acknowledge`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_id: 'current_user' })
            });

            const event = this.events.find(e => e.id === eventId);
            if (event) {
                event.acknowledged = true;
            }

            this.renderEvents();
        } catch (error) {
            console.error('Failed to acknowledge event:', error);
        }
    }

    switchView(viewName) {
        // Update nav
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.toggle('active', item.dataset.view === viewName);
        });

        // Update views
        document.querySelectorAll('.view').forEach(view => {
            view.classList.remove('active');
        });
        document.getElementById(`${viewName}View`).classList.add('active');

        this.currentView = viewName;
    }

    changeGridSize(size) {
        const grid = document.getElementById('cameraGrid');
        grid.className = `camera-grid grid-${size}`;
        this.gridSize = size;
    }

    toggleFullscreen() {
        if (!document.fullscreenElement) {
            document.documentElement.requestFullscreen();
        } else {
            document.exitFullscreen();
        }
    }

    updateEventsBadge() {
        const unacknowledged = this.events.filter(e => !e.acknowledged).length;
        document.getElementById('eventsBadge').textContent = unacknowledged;
    }

    updateCameraCount() {
        const total = this.cameras.size;
        const online = Array.from(this.cameras.values()).filter(c => c.status === 'online').length;

        document.getElementById('allCamerasCount').textContent = total;
        document.getElementById('totalCameras').textContent = total;
        document.getElementById('onlineCameras').textContent = online;
    }

    async updateStats(stats) {
        if (stats) {
            if (stats.today_events !== undefined) {
                document.getElementById('todayEvents').textContent = stats.today_events;
            }
            if (stats.today_falls !== undefined) {
                document.getElementById('todayFalls').textContent = stats.today_falls;
            }
        }
    }

    startStatsPolling() {
        // Poll stats every 30 seconds
        setInterval(async () => {
            try {
                const response = await fetch('/api/stats');
                const stats = await response.json();
                this.updateStats(stats);
            } catch (error) {
                console.error('Failed to fetch stats:', error);
            }
        }, 30000);
    }

    updateSystemStatus(status) {
        const statusEl = document.getElementById('systemStatus');
        const statusMap = {
            'online': '● ONLINE',
            'offline': '● OFFLINE',
            'error': '● ERROR'
        };
        statusEl.textContent = statusMap[status] || status;
        statusEl.style.color = status === 'online' ? 'var(--success-color)' : 'var(--error-color)';
    }

    openCameraFullView(cameraId) {
        window.open(`/camera/${cameraId}`, '_blank', 'width=1280,height=720');
    }

    logout() {
        window.location.href = '/logout';
    }

    filterEvents(type) {
        // Filter implementation
        this.renderEvents();
    }
}

// Initialize dashboard
const dashboard = new NVRDashboard();
