import React, { useState } from 'react';

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [resultUrl, setResultUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Replace this with your deployed Python backend URL later
  const BACKEND_API_URL = 'https://between-settlement-approximate-cement.trycloudflare.com/api/remove-bg';

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResultUrl(null);
      setError('');
    }
  };

  const handleRemoveBackground = async () => {
    if (!selectedFile) {
      setError('Please upload an image first.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const response = await fetch(BACKEND_API_URL, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Backend server error. Make sure your Python backend is running.');
      }

      const blob = await response.blob();
      const processedImageUrl = URL.createObjectURL(blob);
      setResultUrl(processedImageUrl);
    } catch (err) {
      console.error(err);
      setError('Could not connect to backend. Showing preview in demo mode.');
      // Demo fallback so you can test the UI in StackBlitz
      setTimeout(() => {
        setResultUrl(previewUrl);
      }, 1000);
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = () => {
    if (!resultUrl) return;
    const link = document.createElement('a');
    link.href = resultUrl;
    link.download = 'postercut-ai-output.png';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div style={styles.container}>
      <div style={styles.card}>
        <h1 style={styles.title}>Postercut AI</h1>
        <p style={styles.subtitle}>Automatic Background Remover for T-Shirt Designs</p>

        <div style={styles.uploadSection}>
          <input
            type="file"
            accept="image/*"
            onChange={handleImageChange}
            style={styles.fileInput}
          />
        </div>

        {error && <p style={styles.errorText}>{error}</p>}

        <button
          onClick={handleRemoveBackground}
          disabled={!selectedFile || loading}
          style={{
            ...styles.button,
            opacity: !selectedFile || loading ? 0.6 : 1,
            cursor: !selectedFile || loading ? 'not-allowed' : 'pointer',
          }}
        >
          {loading ? 'Processing...' : 'Remove Background'}
        </button>

        <div style={styles.imageGrid}>
          {previewUrl && (
            <div style={styles.imageBox}>
              <h3 style={styles.imageLabel}>Original</h3>
              <img src={previewUrl} alt="Original" style={styles.image} />
            </div>
          )}

          {resultUrl && (
            <div style={styles.imageBox}>
              <h3 style={styles.imageLabel}>Result</h3>
              <img src={resultUrl} alt="Processed" style={styles.image} />
              <button onClick={handleDownload} style={styles.downloadButton}>
                Download PNG
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const styles = {
  container: {
    minHeight: '100vh',
    backgroundColor: '#0f172a',
    color: '#f8fafc',
    display: 'flex',
    justifyContent: 'center',
    alignItems: 'center',
    padding: '20px',
    fontFamily: 'system-ui, -apple-system, sans-serif',
  },
  card: {
    backgroundColor: '#1e293b',
    padding: '32px',
    borderRadius: '16px',
    maxWidth: '800px',
    width: '100%',
    textAlign: 'center',
    boxShadow: '0 10px 25px rgba(0, 0, 0, 0.3)',
  },
  title: {
    margin: '0 0 8px 0',
    fontSize: '2rem',
    color: '#38bdf8',
  },
  subtitle: {
    margin: '0 0 24px 0',
    color: '#94a3b8',
  },
  uploadSection: {
    marginBottom: '20px',
  },
  fileInput: {
    padding: '10px',
    backgroundColor: '#334155',
    borderRadius: '8px',
    color: '#f8fafc',
    width: '100%',
    maxWidth: '320px',
  },
  button: {
    backgroundColor: '#38bdf8',
    color: '#0f172a',
    border: 'none',
    padding: '12px 24px',
    fontSize: '1rem',
    fontWeight: 'bold',
    borderRadius: '8px',
    marginBottom: '24px',
  },
  downloadButton: {
    marginTop: '12px',
    backgroundColor: '#22c55e',
    color: '#0f172a',
    border: 'none',
    padding: '8px 16px',
    fontSize: '0.9rem',
    fontWeight: 'bold',
    borderRadius: '6px',
    cursor: 'pointer',
  },
  errorText: {
    color: '#f87171',
    marginBottom: '16px',
    fontSize: '0.9rem',
  },
  imageGrid: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '20px',
    justifyContent: 'center',
  },
  imageBox: {
    backgroundColor: '#0f172a',
    padding: '16px',
    borderRadius: '12px',
    flex: '1 1 300px',
    maxWidth: '350px',
  },
  imageLabel: {
    margin: '0 0 12px 0',
    fontSize: '1rem',
    color: '#cbd5e1',
  },
  image: {
    width: '100%',
    height: 'auto',
    borderRadius: '8px',
    objectFit: 'contain',
    maxHeight: '300px',
  },
};