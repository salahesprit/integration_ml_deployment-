// ============================================================================
// UNSUPERVISED MODELS - JAVASCRIPT
// Gestion des modèles non supervisés et visualisations PCA 3D
// ============================================================================

let selectedModel = null;
let currentPlotlyChart = null;

document.addEventListener('DOMContentLoaded', function() {
    initializeModelSelection();
    initializeClusterForm();
});

// ============================================================================
// SÉLECTION DU MODÈLE
// ============================================================================
function initializeModelSelection() {
    const modelCards = document.querySelectorAll('.model-card');
    
    modelCards.forEach(card => {
        card.addEventListener('click', function() {
            modelCards.forEach(c => c.classList.remove('selected'));
            this.classList.add('selected');
            selectedModel = this.dataset.model;
            
            showClusterForm();
            loadPCA3D(selectedModel);
            loadClusterStatistics(selectedModel);
        });
    });
}

// ============================================================================
// AFFICHER LE FORMULAIRE DE CLUSTERING
// ============================================================================
function showClusterForm() {
    const formContainer = document.getElementById('cluster-form-container');
    if (formContainer) formContainer.style.display = 'block';
    
    const pcaContainer = document.getElementById('pca-container');
    if (pcaContainer) pcaContainer.style.display = 'block';
    
    const statsContainer = document.getElementById('cluster-stats-container');
    if (statsContainer) statsContainer.style.display = 'block';
}

// ============================================================================
// CHARGER LA VISUALISATION PCA 3D
// ============================================================================
function loadPCA3D(modelName) {
    const pcaDiv = document.getElementById('pca-visualization');
    if (!pcaDiv) return;
    
    pcaDiv.innerHTML = `
        <div class="text-center py-5">
            <div class="loading-spinner"></div>
            <p class="mt-3 text-secondary">Chargement de la visualisation 3D...</p>
        </div>
    `;
    
    fetch(`/api/pca_data/${modelName}`)
        .then(response => response.json())
        .then(data => {
            if (data.error) throw new Error(data.error);
            
            const plotlyData = JSON.parse(data.plotly_json);
            Plotly.newPlot('pca-visualization', plotlyData.data, plotlyData.layout, {
                responsive: true,
                displayModeBar: true,
                modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d'],
                displaylogo: false
            });
            
            currentPlotlyChart = plotlyData;
            showSuccessMessage('Visualisation PCA 3D chargée avec succès');
        })
        .catch(error => {
            console.error('Erreur lors du chargement PCA:', error);
            pcaDiv.innerHTML = `
                <div class="alert alert-warning">
                    <i class="fas fa-exclamation-triangle me-2"></i>
                    Les données PCA 3D ne sont pas disponibles pour ce modèle.
                </div>
            `;
        });
}

// ============================================================================
// CHARGER LES STATISTIQUES DES CLUSTERS
// ============================================================================
function loadClusterStatistics(modelName) {
    const statsContainer = document.getElementById('cluster-statistics');
    if (!statsContainer) return;
    
    showLoader('cluster-statistics');
    
    fetch(`/api/cluster_statistics/${modelName}`)
        .then(response => response.json())
        .then(data => {
            if (data.error) throw new Error(data.error);
            displayClusterStatistics(data);
        })
        .catch(error => {
            console.error('Erreur lors du chargement des statistiques:', error);
            statsContainer.innerHTML = `
                <div class="alert alert-info">
                    <i class="fas fa-info-circle me-2"></i>
                    Les statistiques détaillées ne sont pas disponibles pour ce modèle.
                </div>
            `;
        });
}

// ============================================================================
// AFFICHER LES STATISTIQUES DES CLUSTERS
// ============================================================================
function displayClusterStatistics(clustersData) {
    const statsContainer = document.getElementById('cluster-statistics');
    if (!statsContainer) return;
    
    let html = '<div class="cluster-stats">';
    
    for (let [clusterId, clusterInfo] of Object.entries(clustersData)) {
        const colors = [
            'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
            'linear-gradient(135deg, #f093fb 0%, #f5576c 100%)',
            'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)',
            'linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)'
        ];
        
        const color = colors[parseInt(clusterId) % colors.length];
        
        html += `
            <div class="cluster-card" style="border-left-color: ${color};">
                <h4><i class="fas fa-layer-group me-2"></i>Cluster ${parseInt(clusterId) + 1}</h4>
                <p class="text-muted mb-3">${clusterInfo.cluster_name || 'Profil de cluster'}</p>
                
                <div class="cluster-stat">
                    <span class="cluster-stat-label">Taille</span>
                    <span class="cluster-stat-value">${clusterInfo.size || 'N/A'}</span>
                </div>
                <div class="cluster-stat">
                    <span class="cluster-stat-label">Pourcentage</span>
                    <span class="cluster-stat-value">${formatPercentage(clusterInfo.percentage / 100) || 'N/A'}</span>
                </div>
                <div class="cluster-stat">
                    <span class="cluster-stat-label">Taux de satisfaction</span>
                    <span class="cluster-stat-value">${formatPercentage(clusterInfo.satisfaction_rate / 100) || 'N/A'}</span>
                </div>
                <div class="cluster-stat">
                    <span class="cluster-stat-label">Retard moyen</span>
                    <span class="cluster-stat-value">${formatNumber(clusterInfo.avg_delay)} min</span>
                </div>
                <div class="cluster-stat">
                    <span class="cluster-stat-label">Qualité moyenne</span>
                    <span class="cluster-stat-value">${formatNumber(clusterInfo.avg_quality)}/5</span>
                </div>
            </div>
        `;
    }
    
    html += '</div>';
    statsContainer.innerHTML = html;
    statsContainer.classList.add('fade-in');
}

// ============================================================================
// INITIALISER LE FORMULAIRE DE CLUSTERING
// ============================================================================
function initializeClusterForm() {
    const form = document.getElementById('cluster-form');
    if (!form) return;
    
    form.addEventListener('submit', function(e) {
        e.preventDefault();
        
        if (!selectedModel) {
            showErrorMessage('Veuillez d\'abord sélectionner un modèle');
            return;
        }
        
        const formData = new FormData(form);
        const features = [];
        
        for (let [key, value] of formData.entries()) {
            features.push(parseFloat(value));
        }
        
        predictCluster(selectedModel, features);
    });
}

// ============================================================================
// PRÉDIRE LE CLUSTER
// ============================================================================
function predictCluster(modelName, features) {
    const resultContainer = document.getElementById('cluster-result');
    
    resultContainer.innerHTML = `
        <div class="text-center py-5">
            <div class="loading-spinner"></div>
            <p class="mt-3">Analyse du cluster en cours...</p>
        </div>
    `;
    resultContainer.style.display = 'block';
    
    fetch('/api/cluster_predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: modelName, features: features })
    })
    .then(response => response.json())
    .then(data => displayClusterResult(data))
    .catch(error => {
        console.error('Erreur lors de la prédiction:', error);
        showErrorMessage('Une erreur est survenue lors de la prédiction du cluster');
        resultContainer.style.display = 'none';
    });
}

// ============================================================================
// AFFICHER LE RÉSULTAT DU CLUSTERING
// ============================================================================
function displayClusterResult(data) {
    const resultContainer = document.getElementById('cluster-result');
    
    const colors = [
        'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
        'linear-gradient(135deg, #f093fb 0%, #f5576c 100%)',
        'linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)',
        'linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)'
    ];
    
    const bgGradient = colors[data.cluster % colors.length];
    
    let clusterInfoHTML = '';
    if (data.cluster_info) {
        const info = data.cluster_info;
        clusterInfoHTML = `
            <div class="mt-4">
                <h5>Informations du Cluster</h5>
                <div class="row mt-3">
                    <div class="col-md-6">
                        <p><strong>Nom:</strong> ${info.cluster_name || 'N/A'}</p>
                        <p><strong>Taille:</strong> ${info.size || 'N/A'} passagers</p>
                        <p><strong>Pourcentage:</strong> ${formatPercentage(info.percentage / 100) || 'N/A'}</p>
                    </div>
                    <div class="col-md-6">
                        <p><strong>Satisfaction:</strong> ${formatPercentage(info.satisfaction_rate / 100) || 'N/A'}</p>
                        <p><strong>Retard moyen:</strong> ${formatNumber(info.avg_delay) || 'N/A'} min</p>
                        <p><strong>Qualité moyenne:</strong> ${formatNumber(info.avg_quality) || 'N/A'}/5</p>
                    </div>
                </div>
            </div>
        `;
    }
    
    resultContainer.innerHTML = `
        <div class="prediction-result" style="background: ${bgGradient};">
            <div class="text-center">
                <i class="fas fa-layer-group fa-5x mb-4"></i>
                <h3>Résultat du Clustering</h3>
                <div class="prediction-badge">Cluster ${data.cluster + 1}</div>
                <p class="mt-3 mb-0">Modèle utilisé: <strong>${data.model}</strong></p>
                ${clusterInfoHTML}
            </div>
        </div>
    `;
    
    resultContainer.style.display = 'block';
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ============================================================================
// REMPLIR LE FORMULAIRE AVEC DES EXEMPLES
// ============================================================================
function fillExampleData(type) {
    const examples = {
        premium: { age: 45, flight_distance: 3000, seat_comfort: 5, departure_arrival_convenient: 5, food_drink: 5, online_support: 5, ease_online_booking: 5, onboard_service: 5, leg_room: 5, baggage_handling: 5, checkin_service: 5, cleanliness: 5, online_boarding: 5, departure_delay: 0, arrival_delay: 0 },
        economy: { age: 28, flight_distance: 800, seat_comfort: 3, departure_arrival_convenient: 3, food_drink: 3, online_support: 3, ease_online_booking: 4, onboard_service: 3, leg_room: 2, baggage_handling: 3, checkin_service: 3, cleanliness: 3, online_boarding: 4, departure_delay: 15, arrival_delay: 10 }
    };
    
    const data = examples[type];
    for (let [key, value] of Object.entries(data)) {
        const input = document.getElementById(key);
        if (input) input.value = value;
    }
    
    showSuccessMessage(`Exemple "${type}" chargé avec succès`);
}
