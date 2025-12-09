// filepath: /mllab-web-app/mllab-web-app/app/static/js/app.js
document.addEventListener('DOMContentLoaded', function() {
    const analyzeButton = document.getElementById('analyze-button');
    const resultDiv = document.getElementById('result');

    function renderTable(data) {
        if (!data || data.length === 0) {
            resultDiv.innerHTML = '<p>No model data available.</p>';
            return;
        }
        let html = '<div class="table-responsive"><table class="table table-striped table-sm"><thead><tr>';
        const headers = ["Model","Type","Accuracy","Precision","Recall","F1-Score","MSE","R2","Samples","Notes"];
        headers.forEach(h => html += `<th>${h}</th>`);
        html += '</tr></thead><tbody>';
        data.forEach(row => {
            html += '<tr>';
            html += `<td>${row.Model || '-'}</td>`;
            html += `<td>${row.Type || '-'}</td>`;
            html += `<td>${row.Accuracy !== null && row.Accuracy !== undefined ? row.Accuracy : '-'}</td>`;
            html += `<td>${row.Precision !== null && row.Precision !== undefined ? row.Precision : '-'}</td>`;
            html += `<td>${row.Recall !== null && row.Recall !== undefined ? row.Recall : '-'}</td>`;
            html += `<td>${row["F1-Score"] !== null && row["F1-Score"] !== undefined ? row["F1-Score"] : '-'}</td>`;
            html += `<td>${row.MSE !== null && row.MSE !== undefined ? row.MSE : '-'}</td>`;
            html += `<td>${row.R2 !== null && row.R2 !== undefined ? row.R2 : '-'}</td>`;
            html += `<td>${row.Samples || '-'}</td>`;
            html += `<td>${row.Notes || '-'}</td>`;
            html += '</tr>';
        });
        html += '</tbody></table></div>';
        resultDiv.innerHTML = html;
    }

    if (analyzeButton) {
        analyzeButton.addEventListener('click', function() {
            fetch('/api/models')
                .then(response => response.json())
                .then(data => renderTable(data))
                .catch(error => {
                    console.error('Error fetching models:', error);
                    resultDiv.innerHTML = '<p>Error fetching model list. Please try again.</p>';
                });
        });
    } else {
        // If no button present, try to load table immediately
        fetch('/api/models')
            .then(response => response.json())
            .then(data => renderTable(data))
            .catch(error => {
                console.error('Error fetching models:', error);
                if (resultDiv) resultDiv.innerHTML = '<p>Error fetching model list. Please try again.</p>';
            });
    }
});