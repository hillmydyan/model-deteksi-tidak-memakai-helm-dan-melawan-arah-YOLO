let violationChart = null;

// Konfigurasi Tema Chart.js
Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'Inter', sans-serif";

function initChart() {
    const ctx = document.getElementById('violationChart').getContext('2d');
    violationChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Tidak Pakai Helm',
                    backgroundColor: '#ef4444',
                    borderRadius: 4,
                    data: []
                },
                {
                    label: 'Lawan Arah',
                    backgroundColor: '#f97316',
                    borderRadius: 4,
                    data: []
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    grid: { color: '#334155' }
                },
                x: {
                    grid: { display: false }
                }
            },
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#f8fafc' }
                }
            }
        }
    });
}

function updateChart() {
    fetch('/api/stats')
        .then(response => response.json())
        .then(data => {
            if (data.labels && data.labels.length > 0) {
                violationChart.data.labels = data.labels;
                violationChart.data.datasets[0].data = data.no_helmet;
                violationChart.data.datasets[1].data = data.wrong_way || [];
                violationChart.update();
            }
        })
        .catch(error => console.error('Error fetching stats:', error));
}

function formatTime(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleString('id-ID', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function updateRecentViolations() {
    fetch('/api/recent')
        .then(response => response.json())
        .then(data => {
            const container = document.getElementById('recent_violations');
            container.innerHTML = '';
            
            if (data.length === 0) {
                container.innerHTML = '<p style="color: #94a3b8; text-align: center; padding: 20px;">Belum ada pelanggaran</p>';
                return;
            }

            data.forEach(violation => {
                let typeText, typeClass;
                
                if (violation.violation_type === 'wrong_way') {
                    typeText = 'Lawan Arah';
                    typeClass = 'type-wrongway';
                } else {
                    typeText = 'Tidak Pakai Helm';
                    typeClass = 'type-helmet';
                }
                
                // Construct URL correctly since image_path includes static/captures
                // In database, it's stored as static/captures/img.jpg
                // We just need to add / in front or use url_for equivalent in frontend.
                const imgSrc = '/' + violation.image_path.replace(/\\/g, '/');

                const item = document.createElement('div');
                item.className = 'violation-item';
                item.innerHTML = `
                    <img src="${imgSrc}" class="violation-img" alt="Violation Capture" onerror="this.src='https://via.placeholder.com/80x60?text=No+Image'">
                    <div class="violation-details">
                        <span class="violation-type ${typeClass}">${typeText}</span>
                        <span class="violation-time">${formatTime(violation.timestamp)}</span>
                    </div>
                `;
                container.appendChild(item);
            });
        })
        .catch(error => console.error('Error fetching recent:', error));
}

// Inisialisasi
document.addEventListener('DOMContentLoaded', () => {
    initChart();
    
    // Fetch data awal
    updateChart();
    updateRecentViolations();

    // Polling setiap 3 detik
    setInterval(() => {
        updateChart();
        updateRecentViolations();
    }, 3000);
});
