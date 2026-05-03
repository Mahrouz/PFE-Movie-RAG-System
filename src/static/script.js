const API_URL = window.location.origin;

function switchStage(id, el) {
    document.querySelectorAll('.stage').forEach(s => s.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    document.getElementById(id).classList.add('active');
    el.classList.add('active');
}

function updateFileName() {
    const file = document.getElementById('file-input').files[0];
    if (file) document.getElementById('file-name-display').innerText = file.name;
}

// المرحلة 1 و 2: الرفع والمعالجة
async function handleUpload() {
    const projId = document.getElementById('project-name-input').value;
    const fileInput = document.getElementById('file-input');
    if (!projId || !fileInput.files[0]) return alert("ID et Fichier requis");

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
        const res = await fetch(`${API_URL}/api/v1/data/upload/${projId}`, { method: 'POST', body: formData });
        if (res.ok) {
            document.getElementById('upload-status').innerText = "✓ Upload Réussi";
            document.getElementById('process-area').style.display = 'block';
            document.getElementById('rag-project-id').value = projId; // نقل الاسم لخانة الـ RAG
        }
    } catch (e) { console.error(e); }
}

async function handleProcess() {
    const projId = document.getElementById('project-name-input').value;
    try {
        const res = await fetch(`${API_URL}/api/v1/data/process/${projId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ "chunk_size": 400, "overlap_size": 50, "do_reset": 1 }) //
        });
        if (res.ok) {
            document.getElementById('process-status').innerText = "🚀 Système prêt !";
            // تشغيل الـ Push تلقائياً
            await fetch(`${API_URL}/api/v1/nlp/index/push/${projId}`, { method: 'POST' });
        }
    } catch (e) { console.error(e); }
}

// المرحلة 3-5: RAG Lab
async function executeRAG() {
    const projId = document.getElementById('rag-project-id').value;
    const question = document.getElementById('query-input').value;
    const strategy = document.getElementById('strategy-selector').value; // القيمة من الـ select
    const answerBox = document.getElementById('rag-answer');
    const tableBody = document.querySelector('#results-table tbody');
    const xaiContainer = document.getElementById('xai-container');

    if (!projId || !question) return alert("ID Projet et Question requis");

    answerBox.innerHTML = "Analyse en cours...";
    
    // --- منطق اختيار الرابط المناسب ---
    let endpoint;
    const stageUpper = strategy.toUpperCase();
    
    if (stageUpper === "BM25") {
        endpoint = `${API_URL}/api/v1/nlp/index/search/bm25/${projId}`;
    } else if (stageUpper === "BERT") {
        endpoint = `${API_URL}/api/v1/nlp/index/search/bert/${projId}`;
    } else if (stageUpper === "HYBRID") {
        endpoint = `${API_URL}/api/v1/nlp/index/search/hybrid/${projId}`;
    } else if (stageUpper === "BASELINE" || stageUpper === "LLM") {
        endpoint = `${API_URL}/api/v1/nlp/index/search/baseline/${projId}`;
    } else {
        // الافتراضي هو الـ RAG الكامل
        endpoint = `${API_URL}/api/v1/nlp/index/answer/${projId}`;
    }

    try {
        const res = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ "text": question }) 
        });

        const data = await res.json();
        
        if (res.ok) {
            // حل مشكلة الأسطر الجديدة: تحويل \n إلى <br> واستخدام innerHTML
            const cleanAnswer = data.answer || "Aucun résultat généré.";
            answerBox.innerHTML = cleanAnswer.replace(/\n/g, '<br>');

            // إظهار/إخفاء جدول الـ XAI وعرض النتائج
            if (data.comparison_table && data.comparison_table.length > 0) {
                xaiContainer.style.display = 'block';
                tableBody.innerHTML = data.comparison_table.map((row, i) => `
                    <tr>
                        <td>${i+1}</td>
                        <td title="${row.text_snippet}">${row.text_snippet.substring(0, 50)}...</td>
                        <td>${row.scores.bm25 ? row.scores.bm25.toFixed(2) : '0.00'}</td>
                        <td>${row.scores.bert ? row.scores.bert.toFixed(2) : '0.00'}</td>
                        <td><strong>${row.scores.final_weighted ? row.scores.final_weighted.toFixed(2) : '0.00'}</strong></td>
                    </tr>
                `).join('');
            } else {
                xaiContainer.style.display = 'none';
                tableBody.innerHTML = "";
            }
        } else {
            answerBox.innerText = "Erreur: " + (data.detail || "Inconnue");
        }
    } catch (e) { 
        console.error(e);
        answerBox.innerText = "Erreur Serveur lors de la connexion."; 
    }
}