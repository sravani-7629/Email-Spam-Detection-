/**
 * AI Email Spam Detector - Interactive Frontend Application Script
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const emailInput = document.getElementById('emailInput');
    const charCount = document.getElementById('charCount');
    const wordCount = document.getElementById('wordCount');
    const predictBtn = document.getElementById('predictBtn');
    const clearBtn = document.getElementById('clearBtn');
    const quickSampleSpam = document.getElementById('quickSampleSpam');
    const quickSampleHam = document.getElementById('quickSampleHam');
    const inputAlert = document.getElementById('inputAlert');
    const alertMessage = document.getElementById('alertMessage');
    const loadingIndicator = document.getElementById('loadingIndicator');
    const resultContainer = document.getElementById('resultContainer');
    const resultCard = document.getElementById('resultCard');
    const resultIcon = document.getElementById('resultIcon');
    const resultLabel = document.getElementById('resultLabel');
    const confidenceVal = document.getElementById('confidenceVal');
    const confidenceBar = document.getElementById('confidenceBar');
    const legitimateProbText = document.getElementById('legitimateProbText');
    const spamProbText = document.getElementById('spamProbText');
    const explanationText = document.getElementById('explanationText');
    const keywordTags = document.getElementById('keywordTags');
    const keywordsWrapper = document.getElementById('keywordsWrapper');
    const cleanedTextDebug = document.getElementById('cleanedTextDebug');
    const btnSpinner = document.getElementById('btnSpinner');
    const btnIcon = document.getElementById('btnIcon');

    // Sample templates
    const SAMPLE_SPAM = "URGENT: Your account has been selected for a £1,000 cash reward. Click the link to claim your prize now.";
    const SAMPLE_HAM = "Hi Alex, attached is the project report for your review. Let me know if you have any questions.";

    // Text Counter
    function updateCounters() {
        const text = emailInput.value;
        charCount.textContent = text.length;
        const words = text.trim().split(/\s+/).filter(Boolean);
        wordCount.textContent = words.length;
    }

    emailInput.addEventListener('input', () => {
        updateCounters();
        hideAlert();
    });

    // Alert Helpers
    function showAlert(msg) {
        alertMessage.textContent = msg;
        inputAlert.classList.remove('d-none');
        inputAlert.classList.add('d-flex');
        emailInput.focus();
    }

    function hideAlert() {
        inputAlert.classList.add('d-none');
        inputAlert.classList.remove('d-flex');
    }

    // Clear Button
    clearBtn.addEventListener('click', () => {
        emailInput.value = '';
        updateCounters();
        hideAlert();
        resultContainer.classList.add('d-none');
        emailInput.focus();
    });

    // Quick Sample Buttons
    if (quickSampleSpam) {
        quickSampleSpam.addEventListener('click', () => {
            emailInput.value = SAMPLE_SPAM;
            updateCounters();
            hideAlert();
            handlePredict();
        });
    }

    if (quickSampleHam) {
        quickSampleHam.addEventListener('click', () => {
            emailInput.value = SAMPLE_HAM;
            updateCounters();
            hideAlert();
            handlePredict();
        });
    }

    // Dataset Sample Cards Click Handlers
    document.querySelectorAll('.test-sample-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const sampleText = btn.getAttribute('data-text');
            if (sampleText) {
                emailInput.value = sampleText;
                updateCounters();
                hideAlert();
                // Smooth scroll to predictor card
                document.getElementById('predictor').scrollIntoView({ behavior: 'smooth' });
                handlePredict();
            }
        });
    });

    // Prediction Handler
    async function handlePredict() {
        const email = emailInput.value.trim();

        if (!email) {
            showAlert("Please enter an email in the text box before checking.");
            return;
        }

        hideAlert();
        setLoading(true);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ email: email })
            });

            const data = await response.json();

            if (!response.ok || !data.success) {
                showAlert(data.error || "Failed to analyze message. Please try again.");
                setLoading(false);
                return;
            }

            renderPredictionResult(data);
        } catch (err) {
            console.error("Prediction error:", err);
            showAlert("An error occurred while connecting to the ML prediction API.");
        } finally {
            setLoading(false);
        }
    }

    predictBtn.addEventListener('click', handlePredict);

    // Enter key (Ctrl + Enter) to predict
    emailInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            handlePredict();
        }
    });

    function setLoading(isLoading) {
        if (isLoading) {
            btnSpinner.classList.remove('d-none');
            btnIcon.classList.add('d-none');
            predictBtn.disabled = true;
            loadingIndicator.classList.remove('d-none');
            resultContainer.classList.add('d-none');
        } else {
            btnSpinner.classList.add('d-none');
            btnIcon.classList.remove('d-none');
            predictBtn.disabled = false;
            loadingIndicator.classList.add('d-none');
        }
    }

    function renderPredictionResult(data) {
        const isSpam = data.is_spam;
        const confidence = data.confidence;

        // Reset classes
        resultCard.classList.remove('spam-banner', 'ham-banner');
        confidenceBar.classList.remove('bg-danger', 'bg-success');

        if (isSpam) {
            resultCard.classList.add('spam-banner');
            resultLabel.textContent = "SPAM DETECTED";
            resultIcon.className = "bi bi-shield-x";
            confidenceBar.classList.add('bg-danger');
        } else {
            resultCard.classList.add('ham-banner');
            resultLabel.textContent = "NOT SPAM / HAM";
            resultIcon.className = "bi bi-shield-check";
            confidenceBar.classList.add('bg-success');
        }

        // Confidence score
        confidenceVal.textContent = `${confidence.toFixed(1)}%`;
        confidenceBar.style.width = `${confidence}%`;

        // Probability breakdown
        legitimateProbText.textContent = `${data.legitimate_probability.toFixed(1)}%`;
        spamProbText.textContent = `${data.spam_probability.toFixed(1)}%`;

        // Explanation
        explanationText.textContent = data.explanation;

        // Keywords / Triggers
        keywordTags.innerHTML = '';
        if (data.detected_indicators && data.detected_indicators.length > 0) {
            keywordsWrapper.classList.remove('d-none');
            data.detected_indicators.forEach(tag => {
                const badge = document.createElement('span');
                badge.className = 'badge-keyword';
                badge.textContent = tag;
                keywordTags.appendChild(badge);
            });
        } else {
            const badge = document.createElement('span');
            badge.className = 'badge bg-slate-800 text-secondary border border-slate-700 fs-8';
            badge.textContent = "No high-risk keywords detected";
            keywordTags.appendChild(badge);
        }

        // Cleaned text debug
        cleanedTextDebug.textContent = data.cleaned_text || 'N/A';

        // Reveal result container
        resultContainer.classList.remove('d-none');
    }

    // ============================================================
    // Chart.js Visualizations Initialization
    // ============================================================
    function initCharts() {
        const classDistCanvas = document.getElementById('classDistChart');
        const metricsCanvas = document.getElementById('metricsChart');

        // 1. Class Distribution Chart
        if (classDistCanvas && window.Chart) {
            const ctxDist = classDistCanvas.getContext('2d');
            new Chart(ctxDist, {
                type: 'doughnut',
                data: {
                    labels: ['Ham (Legitimate)', 'Spam (Unwanted)'],
                    datasets: [{
                        data: [4516, 653],
                        backgroundColor: ['#10b981', '#ef4444'],
                        borderColor: '#131b2e',
                        borderWidth: 3,
                        hoverOffset: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: {
                                color: '#94a3b8',
                                font: {
                                    family: "'Plus Jakarta Sans', sans-serif",
                                    size: 11
                                },
                                padding: 14
                            }
                        },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const total = 5169;
                                    const value = context.raw;
                                    const percentage = ((value / total) * 100).toFixed(1);
                                    return ` ${context.label}: ${value.toLocaleString()} (${percentage}%)`;
                                }
                            }
                        }
                    },
                    cutout: '68%'
                }
            });
        }

        // 2. Evaluation Metrics Chart
        if (metricsCanvas && window.Chart) {
            const ctxMetrics = metricsCanvas.getContext('2d');
            new Chart(ctxMetrics, {
                type: 'bar',
                data: {
                    labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                    datasets: [{
                        label: 'Multinomial Naive Bayes (%)',
                        data: [98.55, 98.33, 90.08, 94.02],
                        backgroundColor: [
                            'rgba(59, 130, 246, 0.85)',
                            'rgba(16, 185, 129, 0.85)',
                            'rgba(245, 158, 11, 0.85)',
                            'rgba(139, 92, 246, 0.85)'
                        ],
                        borderColor: ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6'],
                        borderWidth: 1.5,
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            min: 80,
                            max: 100,
                            ticks: {
                                color: '#64748b',
                                font: { family: "'JetBrains Mono', monospace", size: 10 },
                                callback: val => `${val}%`
                            },
                            grid: {
                                color: 'rgba(255, 255, 255, 0.05)'
                            }
                        },
                        x: {
                            ticks: {
                                color: '#94a3b8',
                                font: { family: "'Plus Jakarta Sans', sans-serif", size: 11 }
                            },
                            grid: {
                                display: false
                            }
                        }
                    },
                    plugins: {
                        legend: {
                            display: false
                        },
                        tooltip: {
                            callbacks: {
                                label: context => ` ${context.dataset.label}: ${context.raw}%`
                            }
                        }
                    }
                }
            });
        }
    }

    initCharts();
});
