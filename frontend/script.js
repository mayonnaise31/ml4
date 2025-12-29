// Konfigurasi URL Backend
// Ganti URL di bawah ini sesuai kebutuhan:
// Jika pakai Flask lokal: 'http:///predict'
// Jika pakai Vercel: '/api/index' (atau sesuaikan dengan path function vercel Anda)
const API_URL = 'http:///predict'; 

document.getElementById('cameraForm').addEventListener('submit', async function(e) {
    e.preventDefault();

    // Ambil elemen UI
    const btn = document.getElementById('btnPredict');
    const resultArea = document.getElementById('resultArea');
    const priceText = document.getElementById('priceValue');
    const confText = document.getElementById('confidenceValue');
    const labelResult = document.querySelector('.label-result');

    // Ubah status tombol jadi loading
    btn.disabled = true;
    btn.innerText = 'Sedang Menghitung...';
    resultArea.style.display = 'none';
    resultArea.classList.remove('error');

    // 1. SIAPKAN DATA (Payload)
    // Nama key (sebelah kiri) HARUS SAMA PERSIS dengan 'required_fields' di Python app.py
    const payload = {
        "Model": document.getElementById('Model').value,
        "Release date": parseFloat(document.getElementById('Release_date').value),
        "Max resolution": parseFloat(document.getElementById('Max_resolution').value),
        "Low resolution": parseFloat(document.getElementById('Low_resolution').value),
        "Effective pixels": parseFloat(document.getElementById('Effective_pixels').value),
        "Zoom wide (W)": parseFloat(document.getElementById('Zoom_wide').value),
        "Zoom tele (T)": parseFloat(document.getElementById('Zoom_tele').value),
        "Dimensions": parseFloat(document.getElementById('Dimensions').value),
        "Weight (inc. batteries)": parseFloat(document.getElementById('Weight').value)
    };

    try {
        // 2. KIRIM DATA KE BACKEND
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        const data = await response.json();

        // 3. TAMPILKAN HASIL
        resultArea.style.display = 'block';

        if (response.ok) {
            // Jika sukses (HTTP 200)
            labelResult.innerText = "ESTIMASI HARGA:";
            labelResult.style.color = "#16a085";
            
            // Format angka ke mata uang USD
            const formattedPrice = new Intl.NumberFormat('en-US', {
                style: 'currency',
                currency: 'USD'
            }).format(data.predicted_price);

            const lowConf = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(data.confidence_interval[0]);
            const highConf = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(data.confidence_interval[1]);

            priceText.innerText = formattedPrice;
            priceText.style.color = "#27ae60"; // Warna Hijau
            confText.innerText = `Rentang Kepercayaan (95%): ${lowConf} - ${highConf}`;

        } else {
            // Jika backend mengirim error (misal field kurang)
            throw new Error(data.error || 'Terjadi kesalahan pada server.');
        }

    } catch (error) {
        // Jika koneksi gagal atau error lainnya
        resultArea.style.display = 'block';
        resultArea.classList.add('error');
        
        labelResult.innerText = "ERROR:";
        labelResult.style.color = "#c0392b";
        
        priceText.innerText = "Gagal";
        priceText.style.color = "#c0392b"; // Warna Merah
        confText.innerText = error.message;
        
        console.error('Error detail:', error);
    } finally {
        // Kembalikan tombol ke semula
        btn.disabled = false;
        btn.innerText = 'Hitung Estimasi Harga';
    }
});