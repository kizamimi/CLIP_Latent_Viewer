import os
import json
import open_clip
from PIL import Image
import numpy as np
from tqdm import tqdm
from sklearn.manifold import TSNE
import time
import torch

def create_file_list(root_dir, output_file):
    """
    Traverses a directory and creates a JSON file containing a list of image file paths.

    Args:
        root_dir (str): The root directory to search for images.
        output_file (str): The path to the output JSON file.
    """
    image_extensions = {'.jpg', '.jpeg', '.png'}
    image_paths = []
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_paths.append(os.path.join(subdir, file))

    with open(output_file, 'w') as f:
        json.dump(image_paths, f)

    print(f"Found {len(image_paths)} images. File list saved to {output_file}")

def extract_features(image_paths_file, output_features_file, output_paths_file, batch_size=32):
    """
    Extracts CLIP features from a list of images and saves them.

    Args:
        image_paths_file (str): Path to the JSON file containing image paths.
        output_features_file (str): Path to save the extracted features (.npy).
        output_paths_file (str): Path to save the corresponding file paths (.json).
        batch_size (int): The number of images to process in a single batch.
    """
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the CLIP model and preprocessing function
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k', device=device)
    print("CLIP model loaded.")

    # Load the list of image paths
    with open(image_paths_file, 'r') as f:
        image_paths = json.load(f)
    
    print(f"Found {len(image_paths)} images to process.")

    all_features = []
    processed_paths = []
    
    # Process images in batches
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting features"):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []
        valid_paths_in_batch = []

        for path in batch_paths:
            try:
                # Open and preprocess the image
                image = Image.open(path).convert("RGB")
                batch_images.append(preprocess(image))
                valid_paths_in_batch.append(path)
            except Exception as e:
                print(f"Warning: Skipping image {path} due to error: {e}")

        if not batch_images:
            continue

        # Create a tensor from the batch of images
        batch_tensor = torch.stack(batch_images).to(device)

        # Extract features
        with torch.no_grad():
            features = model.encode_image(batch_tensor)
            # Normalize features
            features /= features.norm(dim=-1, keepdim=True)
        
        all_features.append(features.cpu().numpy())
        processed_paths.extend(valid_paths_in_batch)

    # Concatenate all features into a single NumPy array
    all_features = np.vstack(all_features)

    # Save the features and the corresponding paths
    np.save(output_features_file, all_features)
    with open(output_paths_file, 'w') as f:
        json.dump(processed_paths, f)

    print(f"Feature extraction complete. {len(processed_paths)} features saved to {output_features_file}")
    print(f"Corresponding paths saved to {output_paths_file}")

def reduce_dimensions(features_file, output_file):
    """
    Reduces the dimensionality of features using t-SNE.

    Args:
        features_file (str): Path to the .npy file containing the features.
        output_file (str): Path to save the 2D features.
    """
    print(f"Loading features from {features_file}...")
    features = np.load(features_file)
    
    print(f"Loaded {features.shape[0]} features with {features.shape[1]} dimensions.")
    print("Starting t-SNE dimensionality reduction. This may take a while...")

    # Initialize t-SNE. Using default parameters.
    # n_components=2 for 2D visualization.
    # perplexity=30 is a good starting point.
    # n_iter=1000 is the default number of iterations.
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, verbose=1, n_jobs=-1)

    start_time = time.time()
    
    # Fit and transform the data
    tsne_results = tsne.fit_transform(features)
    
    end_time = time.time()
    print(f"t-SNE completed in {end_time - start_time:.2f} seconds.")

    # Save the results
    np.save(output_file, tsne_results)
    print(f"2D features saved to {output_file}")


if __name__ == "__main__":
    # The directory containing the images.
    dataset_dir = os.path.join('archive', 'DeepFashion2', 'deepfashion2_original_images', 'train', 'image')
    # The output file where the list of image paths will be stored.
    output_json_file = 'image_paths.json'
    create_file_list(dataset_dir, output_json_file)

    # Input file containing the list of image paths
    image_paths_json = 'image_paths.json'
    # Output file for the extracted features
    features_npy = 'clip_features.npy'
    # Output file for the paths of the processed images
    processed_paths_json = 'processed_image_paths.json'

    extract_features(image_paths_json, features_npy, processed_paths_json)

    # Input file containing the high-dimensional features
    features_npy = 'clip_features.npy'
    # Output file for the 2D features
    tsne_npy = 'tsne_features.npy'
    
    reduce_dimensions(features_npy, tsne_npy)
