let currentModel = 'logistic_regression';
document.addEventListener('DOMContentLoaded', function() {
    document.querySelectorAll('.model-selector').forEach(sel => {
        sel.addEventListener('click', function(e) {
            e.preventDefault();
            document.querySelectorAll('.model-selector').forEach(s => s.classList.remove('active'));
            this.classList.add('active');
            currentModel = this.dataset.model;
            if (window.metrics && window.metrics[currentModel]) {
                const m = window.metrics[currentModel];
                document.getElementById('metric-accuracy').textContent = Utils.formatPercent(m.accuracy);
                document.getElementById('metric-precision').textContent = Utils.formatPercent(m.precision);
                document.getElementById('metric-recall').textContent = Utils.formatPercent(m.recall);
                document.getElementById('metric-f1').textContent = Utils.formatPercent(m.f1_score);
            }
            document.getElementById('resultsCard').classList.add('d-none');
        });
    });
    document.getElementById('predictionForm')?.addEventListener('submit', async function(e) {
        e.preventDefault();
        try {
            const data = Utils.getFormData(e.target);
            const features = Utils.formDataToFeatures(data);
            const result = await Utils.fetchAPI('/api/predict/supervised', {
                method: 'POST',
                body: JSON.stringify({model: currentModel, features: features})
            });
            document.getElementById('result-label').textContent = result.prediction_label;
            document.getElementById('result-label').className = result.prediction === 1 ? 'fw-bold mb-3 text-success' : 'fw-bold mb-3 text-danger';
            document.getElementById('result-icon').className = result.prediction === 1 ? 'fas fa-smile fa-4x text-success mb-3' : 'fas fa-frown fa-4x text-danger mb-3';
            document.getElementById('resultsCard').classList.remove('d-none');
            if (result.probability) {
                const pU = (result.probability.non_satisfait || 0) * 100;
                const pS = (result.probability.satisfait || 0) * 100;
                document.getElementById('prob-unsatisfied').style.width = pU + '%';
                document.getElementById('prob-unsatisfied').querySelector('span').textContent = pU.toFixed(1) + '%';
                document.getElementById('prob-satisfied').style.width = pS + '%';
                document.getElementById('prob-satisfied').querySelector('span').textContent = pS.toFixed(1) + '%';
            }
            Utils.showToast('Prédiction réussie!', 'success');
        } catch(e) {
            console.error(e);
            Utils.showToast('Erreur lors de la prédiction', 'error');
        }
    });
    document.querySelector('.model-selector')?.click();
});
