// Fish Detection & Tracking - Main JavaScript

// Utility function to show notifications
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `alert alert-${type}`;
    notification.textContent = message;
    notification.style.position = 'fixed';
    notification.style.top = '20px';
    notification.style.right = '20px';
    notification.style.zIndex = '1000';
    notification.style.maxWidth = '400px';
    notification.style.boxShadow = '0 4px 6px rgba(0, 0, 0, 0.1)';
    
    document.body.appendChild(notification);
    
    setTimeout(() => {
        notification.remove();
    }, 5000);
}

// Update status badges
function updateStatusBadges() {
    fetch('/api/status')
        .then(response => response.json())
        .then(data => {
            // Update last update time
            const lastUpdate = document.getElementById('last-update');
            if (lastUpdate && data.last_update) {
                lastUpdate.textContent = new Date(data.last_update).toLocaleString();
            }
        })
        .catch(error => {
            console.error('Error updating status:', error);
        });
}

// Auto-refresh status every 30 seconds
setInterval(updateStatusBadges, 30000);

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    updateStatusBadges();
});

// Helper function to format file sizes
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Helper function to format duration
function formatDuration(seconds) {
    if (seconds < 60) return `${seconds}s`;
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}m ${remainingSeconds}s`;
}
