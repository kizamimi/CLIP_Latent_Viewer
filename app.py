from flask import Flask, jsonify, send_from_directory
import numpy as np
import json
import os

app = Flask(__name__, static_folder='static')

# Load the processed data
try:
    tsne_features = np.load('tsne_features.npy')
    with open('processed_image_paths.json', 'r') as f:
        image_paths = json.load(f)
except FileNotFoundError:
    print("Error: Make sure 'tsne_features.npy' and 'processed_image_paths.json' exist.")
    tsne_features = np.array([])
    image_paths = []

@app.route('/')
def index():
    """Serves the main HTML page."""
    return send_from_directory('.', 'index.html')

@app.route('/data')
def get_data():
    """Provides the 2D coordinates and image paths to the frontend."""
    if tsne_features.size == 0:
        return jsonify({"error": "Data not loaded"}), 500

    # Combine the data into a single structure for easier processing on the frontend
    data = [
        {
            "x": float(tsne_features[i, 0]),
            "y": float(tsne_features[i, 1]),
            "path": image_paths[i]
        }
        for i in range(len(image_paths))
    ]
    return jsonify(data)

@app.route('/images/<path:filename>')
def get_image(filename):
    """Serves an image from the dataset directory."""
    # IMPORTANT: This is for local development only.
    # In a production environment, you would typically serve images from a dedicated
    # file server or a cloud storage service.
    # The path is constructed to be absolute to allow serving files from outside
    # the project's immediate directory.
    image_directory = os.path.abspath(os.path.join(os.getcwd()))
    return send_from_directory(image_directory, filename)

if __name__ == '__main__':
    print("Starting Flask server...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=True)
