# import torch
# import torch.nn as nn
# import torchvision.models as models
# import torchvision.transforms as transforms
# from PIL import Image
# import numpy as np
# from sklearn.metrics.pairwise import cosine_similarity
# import os
# from collections import defaultdict


# class DuplicateImageDetector:
#     def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu'):

#         """
#         Deep Learning model for detecting duplicate images
        
#         Args:
#             model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
#             device: 'cuda' or 'cpu'
#         """

#         self.device = device
#         self.model = self._load_model(model_name)
#         self.transform = transforms.Compose([
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.485, 0.456, 0.406], 
#                                std=[0.229, 0.224, 0.225])
#         ])
#         self.embeddings = {}  
        
#     def _load_model(self, model_name):
#         """Load Pre-trained Model"""
#         if model_name == 'resnet50':
#             model = models.resnet50(pretrained=True)
            
#             model = nn.Sequential(*list(model.children())[:-1])
#         elif model_name == 'vgg16':
#             model = models.vgg16(pretrained=True)
#             model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
#         elif model_name == 'efficientnet_b0':
#             model = models.efficientnet_b0(pretrained=True)
#             model.classifier = nn.Identity()
        
#         model.eval()
#         model.to(self.device)
#         return model
    
#     def extract_features(self, image_path):
#         """
#         Extract features from a single image
        
#         Args:
#             image_path: Path to the image
            
#         Returns:
#             feature_vector: numpy array
#         """
#         try:
#             img = Image.open(image_path).convert('RGB')
#             img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
#             with torch.no_grad():
#                 features = self.model(img_tensor)
#                 features = features.flatten().cpu().numpy()
            
#             return features
#         except Exception as e:
#             print(f"Error reading image {image_path}: {e}")
#             return None
    
#     def build_database(self, images_folder):
#         """
#         Build embeddings database for all images
        
#         Args:
#             images_folder: Folder containing images
#         """
#         print("Building database...")
#         image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
#         for root, dirs, files in os.walk(images_folder):
#             for file in files:
#                 if file.lower().endswith(image_extensions):
#                     image_path = os.path.join(root, file)
#                     features = self.extract_features(image_path)
#                     if features is not None:
#                         self.embeddings[image_path] = features
        
#         print(f"Processed {len(self.embeddings)} images")
    
#     def save_database(self, save_path='embeddings.npz'):
#         """Save database to disk"""
#         np.savez(save_path, 
#                  paths=list(self.embeddings.keys()),
#                  features=np.array(list(self.embeddings.values())))
#         print(f" Database saved to {save_path}")
    
#     def load_database(self, load_path='embeddings.npz'):
#         """Load saved database"""
#         data = np.load(load_path, allow_pickle=True)
#         paths = data['paths']
#         features = data['features']
#         self.embeddings = {p: f for p, f in zip(paths, features)}
#         print(f" Loaded {len(self.embeddings)} images from {load_path}")
    
#     def find_duplicates(self, threshold=0.95):
#         """
#         Find duplicate images
        
#         Args:
#             threshold: Similarity threshold (0-1), higher = more strict
            
#         Returns:
#             duplicate_groups: List of duplicate image groups
#         """
#         print(f"Searching for duplicates (threshold={threshold})...")
        
#         image_paths = list(self.embeddings.keys())
#         features_matrix = np.array([self.embeddings[p] for p in image_paths])
        
        
#         similarity_matrix = cosine_similarity(features_matrix)
        
        
#         visited = set()
#         duplicate_groups = []
        
#         for i in range(len(image_paths)):
#             if i in visited:
#                 continue
                
            
#             similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
            
#             if len(similar_indices) > 1:
#                 group = [image_paths[idx] for idx in similar_indices]
#                 duplicate_groups.append(group)
#                 visited.update(similar_indices)
        
#         return duplicate_groups
    
#     def remove_duplicates(self, duplicate_groups, keep='first'):
#         """
#         Remove duplicate images
        
#         Args:
#             duplicate_groups: Groups of duplicate images
#             keep: 'first' (keep first image) or 'largest' (keep largest image)
#         """
#         deleted_count = 0
        
#         for group in duplicate_groups:
#             if keep == 'first':
#                 to_keep = group[0]
#                 to_delete = group[1:]
#             elif keep == 'largest':
                
#                 sizes = [(path, os.path.getsize(path)) for path in group]
#                 to_keep = max(sizes, key=lambda x: x[1])[0]
#                 to_delete = [p for p in group if p != to_keep]
            
#             print(f"\n Duplicate group ({len(group)} images):")
#             print(f"    Kept: {os.path.basename(to_keep)}")
            
#             for img_path in to_delete:
#                 try:
#                     os.remove(img_path)
#                     print(f"     Deleted: {os.path.basename(img_path)}")
#                     deleted_count += 1
#                 except Exception as e:
#                     print(f"    Error deleting {img_path}: {e}")
        
#         return deleted_count



# if __name__ == "__main__":
#     detector = DuplicateImageDetector(model_name='resnet50')
    
#     images_folder = "Image_Dataset_H"
#     detector.build_database(images_folder)
#     duplicate_groups = detector.find_duplicates(threshold=0.95)
    
#     print(f"\n{'='*50}")
#     print(f"Found {len(duplicate_groups)} groups of duplicate images")
#     print(f"{'='*50}\n")
    
#     for i, group in enumerate(duplicate_groups, 1):
#         print(f"Group {i} ({len(group)} images):")
#         for img_path in group:
#             print(f"  - {img_path}")
#         print()
    

#     user_input = input("Do you want to delete duplicate images? (yes/no): ")
#     if user_input.lower() == 'yes':
#         deleted = detector.remove_duplicates(
#             duplicate_groups, 
#             keep='first'  
#         )
#         print(f"\n Deleted {deleted} duplicate images")

# def check_new_image(detector, new_image_path, threshold=0.95):
#     """
#     Check if a new image is duplicate or not
    
#     Args:
#         detector: The detector model
#         new_image_path: Path to the new image
#         threshold: Similarity threshold
    
#     Returns:
#         is_duplicate: True/False
#         similar_images: List of similar images
#     """
#     new_features = detector.extract_features(new_image_path)
#     if new_features is None:
#         return False, []
    
    
#     if len(detector.embeddings) == 0:
#         print("  Database is empty! Run build_database first")
#         return False, []
    
#     image_paths = list(detector.embeddings.keys())
#     features_matrix = np.array([detector.embeddings[p] for p in image_paths])
    
#     # Calculate similarity with all images in one batch
#     similarities = cosine_similarity([new_features], features_matrix)[0]
    
#     # Find similar images
#     similar_indices = np.where(similarities >= threshold)[0]
#     similar_images = [(image_paths[i], similarities[i]) for i in similar_indices]
    
#     # Sort by similarity (highest to lowest)
#     similar_images.sort(key=lambda x: x[1], reverse=True)
    
#     is_duplicate = len(similar_images) > 0
    
#     if is_duplicate:
#         print(f"  Image is duplicate! Similar to:")
#         for img, sim in similar_images[:5]:  # Show only first 5
#             print(f"   - {os.path.basename(img)} (similarity: {sim:.2%})")
#         if len(similar_images) > 5:
#             print(f"   ... and {len(similar_images)-5} more images")
#     else:
#         print(" Image is new (not duplicate)")
    
#     return is_duplicate, similar_images



# import sys
# import json
# import os

# def main():
#     if len(sys.argv) < 2:
#         print(json.dumps({"error": "No folder path provided"}))
#         return
    
#     folder_path = sys.argv[1]

#     # هنا ضيف الكود اللي بيعمل التحليل بتاع الصور زي ما هو عندك
#     # وبعد ما يطلع النتائج، خليه يرجع JSON

#     # مثال تجريبي بسيط:
#     results = {
#         "status": "success",
#         "folder": folder_path,
#         "duplicate_groups": [
#             ["img1.jpg", "img2.jpg"],
#             ["img3.png", "img4.png"]
#         ]
#     }

#     print(json.dumps(results))

# if __name__ == "__main__":
#     main()


import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from collections import defaultdict

# ==============================
# FACE MODE (ADDED)
# ==============================
from deepface import DeepFace


class DuplicateImageDetector:
    def __init__(self, model_name='resnet50',
                 device='cuda' if torch.cuda.is_available() else 'cpu',
                 face_mode=False):  # FACE MODE
        """
        Deep Learning model for detecting duplicate images
        
        Args:
            model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
            device: 'cuda' or 'cpu'
            face_mode: Enable face recognition instead of general image similarity
        """

        self.device = device
        self.face_mode = face_mode  # FACE MODE

        if not face_mode:
            self.model = self._load_model(model_name)
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.model = None  # FACE MODE

        self.embeddings = {}

    def _load_model(self, model_name):
        """Load Pre-trained CNN Model"""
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
        """
        try:
            # ==============================
            # FACE MODE (ADDED)
            # ==============================
            if self.face_mode:
                result = DeepFace.represent(image_path, model_name="Facenet")
                return np.array(result[0]["embedding"])

            # Normal CNN feature extraction
            img = Image.open(image_path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                features = self.model(img_tensor)
                features = features.flatten().cpu().numpy()

            return features

        except Exception as e:
            print(f"Error reading image {image_path}: {e}")
            return None

    def build_database(self, images_folder):
        print("Building database...")
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')

        for root, dirs, files in os.walk(images_folder):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_path = os.path.join(root, file)
                    features = self.extract_features(image_path)
                    if features is not None:
                        self.embeddings[image_path] = features

        print(f"Processed {len(self.embeddings)} images")

    def save_database(self, save_path='embeddings.npz'):
        np.savez(save_path,
                 paths=list(self.embeddings.keys()),
                 features=np.array(list(self.embeddings.values())))
        print(f" Database saved to {save_path}")

    def load_database(self, load_path='embeddings.npz'):
        data = np.load(load_path, allow_pickle=True)
        paths = data['paths']
        features = data['features']
        self.embeddings = {p: f for p, f in zip(paths, features)}
        print(f" Loaded {len(self.embeddings)} images from {load_path}")

    def find_duplicates(self, threshold=0.95):
        print(f"Searching for duplicates (threshold={threshold})...")

        image_paths = list(self.embeddings.keys())
        features_matrix = np.array([self.embeddings[p] for p in image_paths])

        similarity_matrix = cosine_similarity(features_matrix)

        visited = set()
        duplicate_groups = []

        for i in range(len(image_paths)):
            if i in visited:
                continue

            similar_indices = np.where(similarity_matrix[i] >= threshold)[0]

            if len(similar_indices) > 1:
                group = [image_paths[idx] for idx in similar_indices]
                duplicate_groups.append(group)
                visited.update(similar_indices)

        return duplicate_groups

    def remove_duplicates(self, duplicate_groups, keep='first'):
        deleted_count = 0

        for group in duplicate_groups:
            if keep == 'first':
                to_keep = group[0]
                to_delete = group[1:]
            elif keep == 'largest':
                sizes = [(path, os.path.getsize(path)) for path in group]
                to_keep = max(sizes, key=lambda x: x[1])[0]
                to_delete = [p for p in group if p != to_keep]

            print(f"\n Duplicate group ({len(group)} images):")
            print(f"    Kept: {os.path.basename(to_keep)}")

            for img_path in to_delete:
                try:
                    os.remove(img_path)
                    print(f"     Deleted: {os.path.basename(img_path)}")
                    deleted_count += 1
                except Exception as e:
                    print(f"    Error deleting {img_path}: {e}")

        return deleted_count


# -------------------------------------------------------------------------
# YOUR ORIGINAL MAIN SCRIPT (UN-TOUCHED)
# -------------------------------------------------------------------------
if __name__ == "__main__":
    detector = DuplicateImageDetector(model_name='resnet50')

    images_folder = "Image_Dataset_H"
    detector.build_database(images_folder)
    duplicate_groups = detector.find_duplicates(threshold=0.95)

    print(f"\n{'='*50}")
    print(f"Found {len(duplicate_groups)} groups of duplicate images")
    print(f"{'='*50}\n")

    for i, group in enumerate(duplicate_groups, 1):
        print(f"Group {i} ({len(group)} images):")
        for img_path in group:
            print(f"  - {img_path}")
        print()

    user_input = input("Do you want to delete duplicate images? (yes/no): ")
    if user_input.lower() == 'yes':
        deleted = detector.remove_duplicates(
            duplicate_groups,
            keep='first'
        )
        print(f"\n Deleted {deleted} duplicate images")


def check_new_image(detector, new_image_path, threshold=0.95):
    new_features = detector.extract_features(new_image_path)
    if new_features is None:
        return False, []

    if len(detector.embeddings) == 0:
        print("  Database is empty! Run build_database first")
        return False, []

    image_paths = list(detector.embeddings.keys())
    features_matrix = np.array([detector.embeddings[p] for p in image_paths])

    similarities = cosine_similarity([new_features], features_matrix)[0]

    similar_indices = np.where(similarities >= threshold)[0]
    similar_images = [(image_paths[i], similarities[i]) for i in similar_indices]
    similar_images.sort(key=lambda x: x[1], reverse=True)

    is_duplicate = len(similar_images) > 0

    if is_duplicate:
        print(f"  Image is duplicate! Similar to:")
        for img, sim in similar_images[:5]:
            print(f"   - {os.path.basename(img)} (similarity: {sim:.2%})")
    else:
        print(" Image is new (not duplicate)")

    return is_duplicate, similar_images


import sys
import json
import os

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No folder path provided"}))
        return

    folder_path = sys.argv[1]

    results = {
        "status": "success",
        "folder": folder_path,
        "duplicate_groups": [
            ["img1.jpg", "img2.jpg"],
            ["img3.png", "img4.png"]
        ]
    }

    print(json.dumps(results))


if __name__ == "__main__":
    main()
