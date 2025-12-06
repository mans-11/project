

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import shutil
import logging
import json
from deepface import DeepFace

# Set up logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("duplicate_image_detector.log")
    ]
)

logger = logging.getLogger()

class DuplicateImageDetector:
    def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu', face_mode=False):
        """
        Deep Learning model for detecting duplicate images
        
        Args:
            model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
            device: 'cuda' or 'cpu'
            face_mode: Enable face recognition instead of general image similarity
        """

        self.device = device
        self.face_mode = face_mode  # Whether to use face recognition or not

        if not face_mode:
            self.model = self._load_model(model_name)
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.model = None  # No need for general CNN model in face mode

        self.embeddings = {}

    def _load_model(self, model_name):
        """Load Pre-trained Model"""
        if model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'vgg16':
            model = models.vgg16(pretrained=True)
            model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=True)
            model.classifier = nn.Identity()

        model.eval()
        model.to(self.device)
        return model

    def extract_features(self, image_path):
        """
        Extract features from a single image
        
        Args:
            image_path: Path to the image
            
        Returns:
            feature_vector: numpy array
        """
        try:
            if self.face_mode:
                # Use DeepFace for facial recognition to extract face embeddings
                result = DeepFace.represent(image_path, model_name="Facenet")
                return np.array(result[0]["embedding"])  # DeepFace returns a list of embeddings

            # For regular image feature extraction (non-face mode)
            img = Image.open(image_path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.model(img_tensor)
                features = features.flatten().cpu().numpy()

            return features
        except Exception as e:
            logger.error(f"Error reading image {image_path}: {e}")
            return None

    def build_database(self, images_folder):
        """
        Build embeddings database for all images
        
        Args:
            images_folder: Folder containing images
        """
        logger.info("Building database...")
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
        for root, dirs, files in os.walk(images_folder):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_path = os.path.join(root, file)
                    features = self.extract_features(image_path)
                    if features is not None:
                        self.embeddings[image_path] = features
                        logger.info(f"Processed: {image_path}")
                    else:
                        # Move images without a face to a separate folder
                        self.move_to_no_face_folder(image_path, images_folder)
        
        logger.info(f"Processed {len(self.embeddings)} images")

    def move_to_no_face_folder(self, image_path, base_folder):
        """
        Move images that don't have faces to a specific folder.
        
        Args:
            image_path: Path to the image
            base_folder: Base folder where the No_Face_Images folder will be created
        """
        no_face_folder = os.path.join(base_folder, "No_Face_Images")
        os.makedirs(no_face_folder, exist_ok=True)
        
        try:
            new_path = os.path.join(no_face_folder, os.path.basename(image_path))
            shutil.move(image_path, new_path)
            logger.info(f"Moved {os.path.basename(image_path)} to {no_face_folder}")
        except Exception as e:
            logger.error(f"Error moving {image_path} to No_Face_Images: {e}")

    def find_duplicates(self, threshold=0.95):
        """
        Find duplicate images
        
        Args:
            threshold: Similarity threshold (0-1), higher = more strict
            
        Returns:
            duplicate_groups: List of duplicate image groups
        """
        logger.info(f"Searching for duplicates (threshold={threshold})...")
        
        image_paths = list(self.embeddings.keys())
        features_matrix = np.array([self.embeddings[p] for p in image_paths])

        similarity_matrix = cosine_similarity(features_matrix)
        
        visited = set()
        duplicate_groups = []
        similarity_data = {}  # To store similarity data

        for i in range(len(image_paths)):
            if i in visited:
                continue
            
            similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
            
            if len(similar_indices) > 1:
                group = [image_paths[idx] for idx in similar_indices]
                duplicate_groups.append(group)
                visited.update(similar_indices)
                
                # Store similarity for the group
                for idx in similar_indices:
                    for j in similar_indices:
                        if i != j:
                            pair = (image_paths[i], image_paths[j])
                            similarity_data[pair] = similarity_matrix[i][j]

        logger.info(f"Found {len(duplicate_groups)} duplicate groups.")
        # Save similarity data to a JSON file
        self.save_similarity_to_json(similarity_data)
        
        return duplicate_groups

    def save_similarity_to_json(self, similarity_data):
        """Save similarity data to a JSON file"""
        try:
            with open('image_similarity.json', 'w') as json_file:
                json.dump(similarity_data, json_file, indent=4)
            logger.info("Similarity data saved to 'image_similarity.json'")
        except Exception as e:
            logger.error(f"Error saving similarity data to JSON: {e}")

    def remove_duplicates(self, duplicate_groups, keep='first'):
        """
        Remove duplicate images
        
        Args:
            duplicate_groups: Groups of duplicate images
            keep: 'first' (keep first image) or 'largest' (keep largest image)
        """
        deleted_count = 0
        
        for group in duplicate_groups:
            if keep == 'first':
                to_keep = group[0]
                to_delete = group[1:]
            elif keep == 'largest':
                sizes = [(path, os.path.getsize(path)) for path in group]
                to_keep = max(sizes, key=lambda x: x[1])[0]
                to_delete = [p for p in group if p != to_keep]
            
            logger.info(f"Duplicate group ({len(group)} images):")
            logger.info(f"    Kept: {os.path.basename(to_keep)}")
            
            for img_path in to_delete:
                try:
                    os.remove(img_path)
                    logger.info(f"     Deleted: {os.path.basename(img_path)}")
                    deleted_count += 1
                except Exception as e:
                    logger.error(f"Error deleting {img_path}: {e}")
        
        return deleted_count

    def classify_similar_images(self, duplicate_groups, base_folder):
        """
        Classify similar images by moving them into a new folder

        Args:
            duplicate_groups: List of duplicate image groups
            base_folder: Base folder where the new folders will be created
        """
        for i, group in enumerate(duplicate_groups, 1):
            # Create a folder for each group
            group_folder = os.path.join(base_folder, f"Group_{i}")
            os.makedirs(group_folder, exist_ok=True)

            logger.info(f"Classifying Group {i}:")
            for img_path in group:
                # Move each image to the new folder
                new_path = os.path.join(group_folder, os.path.basename(img_path))
                shutil.move(img_path, new_path)
                logger.info(f"  Moved: {os.path.basename(img_path)} to {group_folder}")


# Add below code to run
if __name__ == "__main__":
    # Set face_mode to True for face recognition
    detector = DuplicateImageDetector(face_mode=True)
    
    # Set the correct folder path for Image_Dataset_H
    images_folder = r"C:\Users\dell\OneDrive\Desktop\Model_Hazem_de\Image_Dataset_H"  # Path you provided
    detector.build_database(images_folder)
    duplicate_groups = detector.find_duplicates(threshold=0.95)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Found {len(duplicate_groups)} groups of duplicate images")
    logger.info(f"{'='*50}\n")
    
    for i, group in enumerate(duplicate_groups, 1):
        logger.info(f"Group {i} ({len(group)} images):")
        for img_path in group:
            logger.info(f"  - {img_path}")
    
    # Ask the user if they want to classify and move duplicate images
    user_input = input("Do you want to classify and move duplicate images into groups? (yes/no): ")
    if user_input.lower() == 'yes':
        # Call the classify_similar_images function to move duplicates to new folders
        detector.classify_similar_images(duplicate_groups, images_folder)
        logger.info("\nImages have been classified and moved into groups.")
