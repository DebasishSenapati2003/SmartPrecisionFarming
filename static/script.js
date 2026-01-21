document.getElementById("predictForm").addEventListener("submit", async (e) => {
    e.preventDefault();

    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());

    const resBox = document.getElementById("result-box");
    resBox.innerHTML = "<p>🔄 Predicting... Please wait.</p>";
    resBox.classList.remove("hidden");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (result.error) {
            resBox.innerHTML = `<p style="color:red;">❌ Error: ${result.error}</p>`;
            return;
        }

        // ✅ Use bracket notation for all special characters in keys
        resBox.innerHTML = `
            <h3>🌾 Prediction Results</h3>
            <p><b>Recommended Crop:</b> ${result["Predicted_Crop"]}</p>
            <p><b>Recommended Fertilizer:</b> ${result["Predicted_Fertilizer"]}</p>
            <p><b>Water Requirement:</b> ${result["Water_Requirement_LPD"]} L/plant/day</p>
            <p><b>Yield:</b> ${result["Yield_t/ha"]} tons/ha</p>
            <p><b>Price:</b> ₹${result["Price_₹/kg"]} /kg</p>
            <p><b>Production:</b> ${result["Production_kg"]} kg</p>
            <p><b>Income:</b> ₹${result["Income_₹"]}</p>
            <p><b>Investment:</b> ₹${result["Investment_₹"]}</p>
            <h3>🏆 Profit / Loss: ₹${result["Profit_₹"]}</h3>
        `;
    } catch (err) {
        resBox.innerHTML = `<p style="color:red;">⚠️ Network or Server Error: ${err.message}</p>`;
    }
});
