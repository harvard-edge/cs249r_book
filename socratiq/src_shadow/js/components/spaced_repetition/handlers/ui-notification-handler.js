// Toast notifications for flashcard loads and saves. Used by the localStorage
// handler; the IndexedDB handler replaces it with a silent stub.
// Messages are inserted as HTML, so callers must not pass untrusted text.
export class UINotificationHandler {
    constructor(modal) {
        this.modal = modal;
        this.shadowRoot = modal?.shadowRoot;
        this.activeNotifications = new Map();
        this.createNotificationContainer();
    }

    createNotificationContainer() {
        const root = this.shadowRoot || document.body;
        
        if (!root.querySelector('#sr-notification-container')) {
            const container = document.createElement('div');
            container.id = 'sr-notification-container';
            container.style.cssText = `
                position: fixed;
                bottom: 20px;
                right: 20px;
                z-index: 99999;
                display: flex;
                flex-direction: column;
                gap: 8px;
                pointer-events: none;
            `;
            root.appendChild(container);
        } else {
            console.warn("Notification container already exists");
        }
    }

    // Turns a loading toast into a result message that disappears after 3 seconds.
    // Does nothing when id is empty or the toast is gone.
    updateNotification(id, message, type = 'success') {
        if (!id) return;
        
        if (this.activeNotifications.has(id)) {
            clearTimeout(this.activeNotifications.get(id));
            this.activeNotifications.delete(id);
        }

        const notification = (this.shadowRoot || document).getElementById(id);
        if (notification) {
            const bgColor = type === 'success' ? '#dcfce7' : type === 'error' ? '#fee2e2' : '#fff';
            const textColor = type === 'success' ? '#166534' : type === 'error' ? '#991b1b' : '#4b5563';
            const icon = type === 'success' ? 
                '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path></svg>' :
                type === 'error' ? 
                '<svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>' :
                '';
            
            notification.style.background = bgColor;
            notification.innerHTML = `
                <div style="color: ${textColor}; padding: 4px; display: flex; align-items: center; gap: 8px;">
                    ${icon}
                    <span>${message}</span>
                </div>
            `;
            
            const timeout = setTimeout(() => {
                this.removeLoadingState(id);
            }, 3000);
            
            this.activeNotifications.set(id, timeout);
        }
    }

    // Shows a spinner and returns its id for updateNotification or removeLoadingState.
    showLoadingState(message = 'Loading...') {
        const container = (this.shadowRoot || document).querySelector('#sr-notification-container');
        if (!container) {
            console.error('No notification container found');
            return null;
        }

        const id = 'loading-state-' + Date.now();
        const notification = document.createElement('div');
        notification.id = id;
        notification.className = 'sr-notification loading';
        notification.style.cssText = `
            background: white;
            border-radius: 6px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            padding: 12px 16px;
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 200px;
            animation: slideIn 0.3s ease-out;
        `;
        
        notification.innerHTML = `
            <style>
                @keyframes slideIn {
                    from { transform: translateX(100%); opacity: 0; }
                    to { transform: translateX(0); opacity: 1; }
                }
                @keyframes slideOut {
                    from { transform: translateX(0); opacity: 1; }
                    to { transform: translateX(100%); opacity: 0; }
                }
                @keyframes spin {
                    to { transform: rotate(360deg); }
                }
                .sr-spinner {
                    width: 16px;
                    height: 16px;
                    border: 2px solid #e2e8f0;
                    border-top-color: #8e1537;
                    border-radius: 50%;
                    animation: spin 0.8s linear infinite;
                }
            </style>
            <div class="sr-spinner"></div>
            <span style="color: #4b5563;">${message}</span>
        `;
        
        container.appendChild(notification);

        // Remove the toast after 10 seconds even if the caller never finishes it.
        const timeout = setTimeout(() => {
            this.removeLoadingState(id);
        }, 10000);
        
        this.activeNotifications.set(id, timeout);
        return id;
    }

    removeLoadingState(id) {
        if (this.activeNotifications.has(id)) {
            clearTimeout(this.activeNotifications.get(id));
            this.activeNotifications.delete(id);
        }

        const notification = (this.shadowRoot || document).getElementById(id);
        if (notification) {
            notification.style.animation = 'slideOut 0.3s ease-in forwards';
            setTimeout(() => notification.remove(), 300);
        }
    }
}
