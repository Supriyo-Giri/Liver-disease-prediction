async function predict() {

    const resultBox = document.getElementById("result");

    const data = {
        Age: parseFloat(document.getElementById("age").value),
        Gender: parseInt(document.getElementById("gender").value),
        Total_Bilirubin: parseFloat(document.getElementById("tb").value),
        Direct_Bilirubin: parseFloat(document.getElementById("db").value),
        Alkaline_Phosphotase: parseFloat(document.getElementById("alk").value),
        Alamine_Aminotransferase: parseFloat(document.getElementById("alt").value),
        Aspartate_Aminotransferase: parseFloat(document.getElementById("ast").value),
        Total_Proteins: parseFloat(document.getElementById("tp").value), // ✅ FIXED
        Albumin: parseFloat(document.getElementById("alb").value),
        Albumin_and_Globulin_Ratio: parseFloat(document.getElementById("agr").value)
    };

    // Validation
    for (let key in data) {
        if (isNaN(data[key])) {
            resultBox.className = "result-box danger";
            resultBox.innerText = "❌ Fill all fields correctly";
            return;
        }
    }

    resultBox.className = "result-box";
    resultBox.innerText = "⏳ Predicting...";
    resultBox.classList.remove("hidden");

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error("Server error");
        }

        const result = await response.json();

        if (result.prediction === 1) {
            resultBox.className = "result-box danger";
            resultBox.innerText =
                `⚠️ Liver Disease Detected\nProbability: ${(result.probability * 100).toFixed(2)}%`;
        } else {
            resultBox.className = "result-box success";
            resultBox.innerText =
                `✅ Healthy\nConfidence: ${((1 - result.probability) * 100).toFixed(2)}%`;
        }

    } catch (error) {
        resultBox.className = "result-box danger";
        resultBox.innerText = "❌ Backend connection failed";
        console.error(error);
    }
}