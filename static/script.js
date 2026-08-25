document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const predictBtn = document.getElementById('predict-btn');
    const randomizeBtn = document.getElementById('randomize-btn');
    const btnText = predictBtn.querySelector('.btn-text');
    const spinner = document.getElementById('loading-spinner');
    
    const gaugeFill = document.getElementById('gauge-fill');
    const riskPercentageText = document.getElementById('risk-percentage');
    
    const statusBox = document.getElementById('status-box');
    const statusTitle = document.getElementById('status-title');
    const statusDesc = document.getElementById('status-desc');

    // Generate random patient data
    randomizeBtn.addEventListener('click', () => {
        // Safe, typical ranges but with slight variations to sometimes trigger high risk
        const isHighRisk = Math.random() > 0.65; // 35% chance to generate a high risk profile
        
        const ageVal = (Math.random() * 35 + 45).toFixed(1); // 45-80
        const bmiVal = (Math.random() * 15 + (isHighRisk ? 28 : 21)).toFixed(1);
        document.getElementById('age').value = ageVal;
        document.getElementById('bmi').value = bmiVal;
        
        if (isHighRisk) {
            document.getElementById('creatinine').value = (Math.random() * 1.5 + 1.3).toFixed(2); // 1.3-2.8
            document.getElementById('bun').value = (Math.random() * 25 + 22).toFixed(1); // 22-47
            document.getElementById('ckd').checked = Math.random() > 0.3;
            document.getElementById('diabetes').checked = Math.random() > 0.4;
            document.getElementById('hypertension').checked = Math.random() > 0.3;
            document.getElementById('surgical_service').value = Math.random() > 0.5 ? 'service_cardiothoracic' : 'service_surgery';
        } else {
            document.getElementById('creatinine').value = (Math.random() * 0.4 + 0.7).toFixed(2); // 0.7-1.1
            document.getElementById('bun').value = (Math.random() * 10 + 10).toFixed(1); // 10-20
            document.getElementById('ckd').checked = false;
            document.getElementById('diabetes').checked = Math.random() > 0.8;
            document.getElementById('hypertension').checked = Math.random() > 0.7;
            document.getElementById('surgical_service').value = 'service_surgery';
        }

        document.getElementById('obesity').checked = parseFloat(bmiVal) >= 30.0;
        document.getElementById('sex_male').value = Math.random() > 0.4 ? "1" : "0";
        
        // Randomize other vitals/labs normally
        document.getElementById('hr').value = (Math.random() * 35 + 65).toFixed(1);
        document.getElementById('sbp').value = (Math.random() * 40 + (isHighRisk ? 130 : 110)).toFixed(1);
        document.getElementById('dbp').value = (Math.random() * 25 + 65).toFixed(1);
        document.getElementById('mbp').value = (Math.random() * 25 + 75).toFixed(1);
        document.getElementById('sodium').value = (Math.random() * 8 + 136).toFixed(1);
        document.getElementById('potassium').value = (Math.random() * 1.5 + 3.6).toFixed(1);
        document.getElementById('hemoglobin').value = (Math.random() * 4 + (isHighRisk ? 9.5 : 12.5)).toFixed(1);
        document.getElementById('platelets').value = (Math.random() * 180 + 160).toFixed(1);
        document.getElementById('glucose').value = (Math.random() * 60 + (isHighRisk ? 130 : 90)).toFixed(1);
        document.getElementById('albumin').value = (Math.random() * 1.2 + (isHighRisk ? 2.8 : 3.8)).toFixed(1);
        document.getElementById('ast').value = (Math.random() * 30 + 15).toFixed(1);
        document.getElementById('alt').value = (Math.random() * 30 + 15).toFixed(1);
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI Loading State
        predictBtn.disabled = true;
        btnText.classList.add('hidden');
        spinner.classList.remove('hidden');
        
        statusTitle.textContent = "Analyzing Patient Similarity...";
        statusDesc.textContent = "Embedding clinical and laboratory multi-view features into inductive GATv2 graph network.";
        statusBox.className = "status-box";
        
        // Gather data
        const formData = new FormData(form);
        const patientData = {};
        
        // Parse numerical inputs
        formData.forEach((value, key) => {
            const num = parseFloat(value);
            if (!isNaN(num)) {
                patientData[key] = num;
            }
        });

        // Parse Surgical Service one-hot
        const svc = document.getElementById('surgical_service').value;
        ['service_surgery', 'service_cardiothoracic', 'service_urology', 'service_obstetrics'].forEach(s => {
            patientData[s] = (svc === s) ? 1.0 : 0.0;
        });

        // Parse Comorbidities checkboxes
        ['diabetes', 'hypertension', 'ckd', 'obesity'].forEach(c => {
            const el = document.getElementById(c);
            patientData[c] = (el && el.checked) ? 1.0 : 0.0;
        });

        // Auto-detect obesity from BMI if checked or BMI >= 30
        if (patientData['bmi'] >= 30.0) {
            patientData['obesity'] = 1.0;
        }

        // Sex
        patientData['sex_male'] = parseFloat(document.getElementById('sex_male').value) || 0.0;

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(patientData),
            });

            const result = await response.json();

            if (response.ok && result.success) {
                if (result.threshold) {
                    const threshPercent = Math.round(result.threshold * 100);
                    const threshBadge = document.getElementById('tech-threshold');
                    if (threshBadge) {
                        threshBadge.textContent = `Dynamic Threshold (${threshPercent}%)`;
                    }
                }
                updateUI(result.risk_percentage, result.prediction_class);
            } else {
                showError(result.error || "Prediction failed.");
            }
        } catch (error) {
            showError("Network error. Make sure the Flask server is running.");
            console.error(error);
        } finally {
            // Restore UI State
            predictBtn.disabled = false;
            btnText.classList.remove('hidden');
            spinner.classList.add('hidden');
        }
    });

    function updateUI(percentage, predClass) {
        // Animate numbers
        animateValue(riskPercentageText, 0, percentage, 1500);

        // Update Gauge
        // The path length is 125.6. 0 offset = full, 125.6 offset = empty.
        const offset = 125.6 - (percentage / 100) * 125.6;
        gaugeFill.style.strokeDashoffset = offset;

        // Colors & Text based on risk
        if (predClass === 1) {
            gaugeFill.style.stroke = "var(--risk-high)";
            statusBox.className = "status-box high-risk";
            statusTitle.textContent = "High AKI Risk Detected!";
            statusDesc.textContent = "The Graph Neural Network predicts this patient is highly likely to develop Acute Kidney Injury within 24 hours post-surgery based on similarity to known high-risk cases.";
        } else {
            gaugeFill.style.stroke = "var(--risk-low)";
            statusBox.className = "status-box low-risk";
            statusTitle.textContent = "Low Risk";
            statusDesc.textContent = "The model predicts standard recovery with minimal risk of postoperative Acute Kidney Injury. Routine monitoring recommended.";
        }
    }

    function showError(msg) {
        statusBox.className = "status-box high-risk";
        statusTitle.textContent = "Error";
        statusDesc.textContent = msg;
        gaugeFill.style.strokeDashoffset = 125.6;
        riskPercentageText.textContent = "--";
    }

    function animateValue(obj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            
            // Ease out quad
            const easeProgress = progress * (2 - progress);
            
            obj.innerHTML = (start + easeProgress * (end - start)).toFixed(1);
            if (progress < 1) {
                window.requestAnimationFrame(step);
            } else {
                obj.innerHTML = end.toFixed(2);
            }
        };
        window.requestAnimationFrame(step);
    }
});
