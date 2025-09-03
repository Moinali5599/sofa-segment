import React, { useState, useRef } from 'react';
import './App.css';

function App() {
  const [apiKey, setApiKey] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [segmentedImage, setSegmentedImage] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef();

  const handleFileChange = (event) => {
    const file = event.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setSegmentedImage(null);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) {
      setError('Please select a file first.');
      return;
    }
    if (!apiKey) {
      setError('Please enter your API key.');
      return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: {
          'x-api-key': apiKey,
        },
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Something went wrong');
      }

      const imageBlob = await response.blob();
      setSegmentedImage(URL.createObjectURL(imageBlob));
      setError(null);
    } catch (err) {
      setError(err.message);
      setSegmentedImage(null);
    }
  };

  return (
    <div className="App">
      <h1>Image Segmentation</h1>
      <div className="api-key-input">
        <label htmlFor="apiKey">API Key:</label>
        <input
          type="text"
          id="apiKey"
          value={apiKey}
          onChange={(e) => setApiKey(e.target.value)}
          placeholder="Enter your API key"
        />
      </div>
      <div className="upload-section">
        <input type="file" onChange={handleFileChange} ref={fileInputRef} />
        <button onClick={handleUpload}>Segment Image</button>
      </div>

      {error && <p className="error">{error}</p>}

      <div className="images-container">
        {preview && (
          <div className="image-card">
            <h2>Original Image</h2>
            <img src={preview} alt="Original" />
          </div>
        )}
        {segmentedImage && (
          <div className="image-card">
            <h2>Segmented Image</h2>
            <img src={segmentedImage} alt="Segmented" />
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
