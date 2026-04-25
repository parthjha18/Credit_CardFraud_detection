document.getElementById('prediction-form').addEventListener('submit', async function(e) {
    e.preventDefault();

    const amount = parseFloat(document.getElementById('amount').value);
    const merchant = document.getElementById('merchant').value;
    const location = document.getElementById('location').value;

    // UI Elements
    const btn = document.getElementById('submit-btn');
    const btnText = btn.querySelector('span');
    const loading = document.getElementById('loading');
    const initialState = document.getElementById('initial-state');
    const resultBox = document.getElementById('result-box');
    const statusIcon = document.getElementById('status-icon');
    const resultText = document.getElementById('result-text');
    const riskScore = document.getElementById('risk-score');
    const confidenceScore = document.getElementById('confidence-score');
    const actionText = document.getElementById('action-text');

    // Reset UI before fetch
    initialState.classList.add('hidden');
    resultBox.classList.add('hidden');
    resultBox.classList.remove('safe-result', 'fraud-result');
    loading.classList.remove('hidden');
    
    btn.disabled = true;
    btnText.innerText = "Analyzing...";

    // Prepare Payload
    const payload = {
        amount: amount,
        merchant: merchant,
        location: location
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        // Simulate network delay for effect (makes the presentation look more like it's "thinking")
        await new Promise(resolve => setTimeout(resolve, 1200));

        const isFraud = data.prediction === 1;
        const fraudProb = data.probability * 100; // Probability of fraud
        
        loading.classList.add('hidden');
        resultBox.classList.remove('hidden');

        // Format metrics
        riskScore.innerText = `${fraudProb.toFixed(1)} / 100`;
        
        if (isFraud) {
            resultBox.classList.add('fraud-result');
            statusIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
            resultText.innerText = "Fraudulent Transaction Blocked";
            
            // If it's fraud, confidence is the probability of fraud
            confidenceScore.innerText = `${fraudProb.toFixed(2)}%`;
            actionText.innerText = "Action taken: Transaction declined and account flagged.";
        } else {
            resultBox.classList.add('safe-result');
            statusIcon.innerHTML = '<i class="fa-solid fa-check"></i>';
            resultText.innerText = "Transaction Verified Safe";
            
            // If it's safe, confidence is 100 - probability of fraud
            const safeConfidence = 100 - fraudProb;
            confidenceScore.innerText = `${safeConfidence.toFixed(2)}%`;
            actionText.innerText = "Action taken: Transaction approved and processed.";
        }

    } catch (error) {
        console.error('Error fetching prediction:', error);
        alert('Server connection failed. Ensure Flask is running.');
        loading.classList.add('hidden');
        initialState.classList.remove('hidden');
    } finally {
        // Re-enable UI
        btn.disabled = false;
        btnText.innerText = "Analyze Transaction";
    }
});
