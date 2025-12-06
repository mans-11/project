# # import torch
# # import torch.nn as nn
# # import torchvision.models as models
# # import torchvision.transforms as transforms
# # from PIL import Image
# # import numpy as np
# # from sklearn.metrics.pairwise import cosine_similarity
# # import os
# # from collections import defaultdict


# # class DuplicateImageDetector:
# #     def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu'):

# #         """
# #         Deep Learning model for detecting duplicate images
        
# #         Args:
# #             model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
# #             device: 'cuda' or 'cpu'
# #         """

# #         self.device = device
# #         self.model = self._load_model(model_name)
# #         self.transform = transforms.Compose([
# #             transforms.Resize((224, 224)),
# #             transforms.ToTensor(),
# #             transforms.Normalize(mean=[0.485, 0.456, 0.406], 
# #                                std=[0.229, 0.224, 0.225])
# #         ])
# #         self.embeddings = {}  
        
# #     def _load_model(self, model_name):
# #         """Load Pre-trained Model"""
# #         if model_name == 'resnet50':
# #             model = models.resnet50(pretrained=True)
            
# #             model = nn.Sequential(*list(model.children())[:-1])
# #         elif model_name == 'vgg16':
# #             model = models.vgg16(pretrained=True)
# #             model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
# #         elif model_name == 'efficientnet_b0':
# #             model = models.efficientnet_b0(pretrained=True)
# #             model.classifier = nn.Identity()
        
# #         model.eval()
# #         model.to(self.device)
# #         return model
    
# #     def extract_features(self, image_path):
# #         """
# #         Extract features from a single image
        
# #         Args:
# #             image_path: Path to the image
            
# #         Returns:
# #             feature_vector: numpy array
# #         """
# #         try:
# #             img = Image.open(image_path).convert('RGB')
# #             img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
# #             with torch.no_grad():
# #                 features = self.model(img_tensor)
# #                 features = features.flatten().cpu().numpy()
            
# #             return features
# #         except Exception as e:
# #             print(f"Error reading image {image_path}: {e}")
# #             return None
    
# #     def build_database(self, images_folder):
# #         """
# #         Build embeddings database for all images
        
# #         Args:
# #             images_folder: Folder containing images
# #         """
# #         print("Building database...")
# #         image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
# #         for root, dirs, files in os.walk(images_folder):
# #             for file in files:
# #                 if file.lower().endswith(image_extensions):
# #                     image_path = os.path.join(root, file)
# #                     features = self.extract_features(image_path)
# #                     if features is not None:
# #                         self.embeddings[image_path] = features
        
# #         print(f"Processed {len(self.embeddings)} images")
    
# #     def save_database(self, save_path='embeddings.npz'):
# #         """Save database to disk"""
# #         np.savez(save_path, 
# #                  paths=list(self.embeddings.keys()),
# #                  features=np.array(list(self.embeddings.values())))
# #         print(f" Database saved to {save_path}")
    
# #     def load_database(self, load_path='embeddings.npz'):
# #         """Load saved database"""
# #         data = np.load(load_path, allow_pickle=True)
# #         paths = data['paths']
# #         features = data['features']
# #         self.embeddings = {p: f for p, f in zip(paths, features)}
# #         print(f" Loaded {len(self.embeddings)} images from {load_path}")
    
# #     def find_duplicates(self, threshold=0.95):
# #         """
# #         Find duplicate images
        
# #         Args:
# #             threshold: Similarity threshold (0-1), higher = more strict
            
# #         Returns:
# #             duplicate_groups: List of duplicate image groups
# #         """
# #         print(f"Searching for duplicates (threshold={threshold})...")
        
# #         image_paths = list(self.embeddings.keys())
# #         features_matrix = np.array([self.embeddings[p] for p in image_paths])
        
        
# #         similarity_matrix = cosine_similarity(features_matrix)
        
        
# #         visited = set()
# #         duplicate_groups = []
        
# #         for i in range(len(image_paths)):
# #             if i in visited:
# #                 continue
                
            
# #             similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
            
# #             if len(similar_indices) > 1:
# #                 group = [image_paths[idx] for idx in similar_indices]
# #                 duplicate_groups.append(group)
# #                 visited.update(similar_indices)
        
# #         return duplicate_groups
    
# #     def remove_duplicates(self, duplicate_groups, keep='first'):
# #         """
# #         Remove duplicate images
        
# #         Args:
# #             duplicate_groups: Groups of duplicate images
# #             keep: 'first' (keep first image) or 'largest' (keep largest image)
# #         """
# #         deleted_count = 0
        
# #         for group in duplicate_groups:
# #             if keep == 'first':
# #                 to_keep = group[0]
# #                 to_delete = group[1:]
# #             elif keep == 'largest':
                
# #                 sizes = [(path, os.path.getsize(path)) for path in group]
# #                 to_keep = max(sizes, key=lambda x: x[1])[0]
# #                 to_delete = [p for p in group if p != to_keep]
            
# #             print(f"\n Duplicate group ({len(group)} images):")
# #             print(f"    Kept: {os.path.basename(to_keep)}")
            
# #             for img_path in to_delete:
# #                 try:
# #                     os.remove(img_path)
# #                     print(f"     Deleted: {os.path.basename(img_path)}")
# #                     deleted_count += 1
# #                 except Exception as e:
# #                     print(f"    Error deleting {img_path}: {e}")
        
# #         return deleted_count



# # if __name__ == "__main__":
# #     detector = DuplicateImageDetector(model_name='resnet50')
    
# #     images_folder = "Image_Dataset_H"
# #     detector.build_database(images_folder)
# #     duplicate_groups = detector.find_duplicates(threshold=0.95)
    
# #     print(f"\n{'='*50}")
# #     print(f"Found {len(duplicate_groups)} groups of duplicate images")
# #     print(f"{'='*50}\n")
    
# #     for i, group in enumerate(duplicate_groups, 1):
# #         print(f"Group {i} ({len(group)} images):")
# #         for img_path in group:
# #             print(f"  - {img_path}")
# #         print()
    

# #     user_input = input("Do you want to delete duplicate images? (yes/no): ")
# #     if user_input.lower() == 'yes':
# #         deleted = detector.remove_duplicates(
# #             duplicate_groups, 
# #             keep='first'  
# #         )
# #         print(f"\n Deleted {deleted} duplicate images")

# # def check_new_image(detector, new_image_path, threshold=0.95):
# #     """
# #     Check if a new image is duplicate or not
    
# #     Args:
# #         detector: The detector model
# #         new_image_path: Path to the new image
# #         threshold: Similarity threshold
    
# #     Returns:
# #         is_duplicate: True/False
# #         similar_images: List of similar images
# #     """
# #     new_features = detector.extract_features(new_image_path)
# #     if new_features is None:
# #         return False, []
    
    
# #     if len(detector.embeddings) == 0:
# #         print("  Database is empty! Run build_database first")
# #         return False, []
    
# #     image_paths = list(detector.embeddings.keys())
# #     features_matrix = np.array([detector.embeddings[p] for p in image_paths])
    
# #     # Calculate similarity with all images in one batch
# #     similarities = cosine_similarity([new_features], features_matrix)[0]
    
# #     # Find similar images
# #     similar_indices = np.where(similarities >= threshold)[0]
# #     similar_images = [(image_paths[i], similarities[i]) for i in similar_indices]
    
# #     # Sort by similarity (highest to lowest)
# #     similar_images.sort(key=lambda x: x[1], reverse=True)
    
# #     is_duplicate = len(similar_images) > 0
    
# #     if is_duplicate:
# #         print(f"  Image is duplicate! Similar to:")
# #         for img, sim in similar_images[:5]:  # Show only first 5
# #             print(f"   - {os.path.basename(img)} (similarity: {sim:.2%})")
# #         if len(similar_images) > 5:
# #             print(f"   ... and {len(similar_images)-5} more images")
# #     else:
# #         print(" Image is new (not duplicate)")
    
# #     return is_duplicate, similar_images



# # import sys
# # import json
# # import os

# # def main():
# #     if len(sys.argv) < 2:
# #         print(json.dumps({"error": "No folder path provided"}))
# #         return
    
# #     folder_path = sys.argv[1]

# #     # هنا ضيف الكود اللي بيعمل التحليل بتاع الصور زي ما هو عندك
# #     # وبعد ما يطلع النتائج، خليه يرجع JSON

# #     # مثال تجريبي بسيط:
# #     results = {
# #         "status": "success",
# #         "folder": folder_path,
# #         "duplicate_groups": [
# #             ["img1.jpg", "img2.jpg"],
# #             ["img3.png", "img4.png"]
# #         ]
# #     }

# #     print(json.dumps(results))

# # if __name__ == "__main__":
# #     main()

# import torch
# import torch.nn as nn
# import torchvision.models as models
# import torchvision.transforms as transforms
# from PIL import Image
# import numpy as np
# from sklearn.metrics.pairwise import cosine_similarity
# import os
# from collections import defaultdict

# # Import DeepFace for face recognition
# from deepface import DeepFace

# class DuplicateImageDetector:
#     def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu', face_mode=False):
#         """
#         Deep Learning model for detecting duplicate images
        
#         Args:
#             model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
#             device: 'cuda' or 'cpu'
#             face_mode: Enable face recognition instead of general image similarity
#         """

#         self.device = device
#         self.face_mode = face_mode  # Whether to use face recognition or not

#         if not face_mode:
#             self.model = self._load_model(model_name)
#             self.transform = transforms.Compose([
#                 transforms.Resize((224, 224)),
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                      std=[0.229, 0.224, 0.225])
#             ])
#         else:
#             self.model = None  # No need for general CNN model in face mode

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
#             if self.face_mode:
#                 # Use DeepFace for facial recognition to extract face embeddings
#                 result = DeepFace.represent(image_path, model_name="Facenet")
#                 return np.array(result[0]["embedding"])  # DeepFace returns a list of embeddings

#             # For regular image feature extraction (non-face mode)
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
# # import torch
# # import torch.nn as nn
# # import torchvision.models as models
# # import torchvision.transforms as transforms
# # from PIL import Image
# # import numpy as np
# # from sklearn.metrics.pairwise import cosine_similarity
# # import os
# # from collections import defaultdict
# # import shutil

# # # Import DeepFace for face recognition
# # from deepface import DeepFace

# # class DuplicateImageDetector:
# #     def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu', face_mode=False):
# #         """
# #         Deep Learning model for detecting duplicate images
        
# #         Args:
# #             model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
# #             device: 'cuda' or 'cpu'
# #             face_mode: Enable face recognition instead of general image similarity
# #         """

# #         self.device = device
# #         self.face_mode = face_mode  # Whether to use face recognition or not

# #         if not face_mode:
# #             self.model = self._load_model(model_name)
# #             self.transform = transforms.Compose([
# #                 transforms.Resize((224, 224)),
# #                 transforms.ToTensor(),
# #                 transforms.Normalize(mean=[0.485, 0.456, 0.406],
# #                                      std=[0.229, 0.224, 0.225])
# #             ])
# #         else:
# #             self.model = None  # No need for general CNN model in face mode

# #         self.embeddings = {}

# #     def _load_model(self, model_name):
# #         """Load Pre-trained Model"""
# #         if model_name == 'resnet50':
# #             model = models.resnet50(pretrained=True)
# #             model = nn.Sequential(*list(model.children())[:-1])
# #         elif model_name == 'vgg16':
# #             model = models.vgg16(pretrained=True)
# #             model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
# #         elif model_name == 'efficientnet_b0':
# #             model = models.efficientnet_b0(pretrained=True)
# #             model.classifier = nn.Identity()

# #         model.eval()
# #         model.to(self.device)
# #         return model

# #     def extract_features(self, image_path):
# #         """
# #         Extract features from a single image
        
# #         Args:
# #             image_path: Path to the image
            
# #         Returns:
# #             feature_vector: numpy array
# #         """
# #         try:
# #             if self.face_mode:
# #                 # Use DeepFace for facial recognition to extract face embeddings
# #                 result = DeepFace.represent(image_path, model_name="Facenet")
# #                 return np.array(result[0]["embedding"])  # DeepFace returns a list of embeddings

# #             # For regular image feature extraction (non-face mode)
# #             img = Image.open(image_path).convert('RGB')
# #             img_tensor = self.transform(img).unsqueeze(0).to(self.device)

# #             with torch.no_grad():
# #                 features = self.model(img_tensor)
# #                 features = features.flatten().cpu().numpy()

# #             return features
# #         except Exception as e:
# #             print(f"Error reading image {image_path}: {e}")
# #             return None

# #     def build_database(self, images_folder):
# #         """
# #         Build embeddings database for all images
        
# #         Args:
# #             images_folder: Folder containing images
# #         """
# #         print("Building database...")
# #         image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
# #         for root, dirs, files in os.walk(images_folder):
# #             for file in files:
# #                 if file.lower().endswith(image_extensions):
# #                     image_path = os.path.join(root, file)
# #                     features = self.extract_features(image_path)
# #                     if features is not None:
# #                         self.embeddings[image_path] = features
        
# #         print(f"Processed {len(self.embeddings)} images")

# #     def save_database(self, save_path='embeddings.npz'):
# #         """Save database to disk"""
# #         np.savez(save_path, 
# #                  paths=list(self.embeddings.keys()),
# #                  features=np.array(list(self.embeddings.values())))
# #         print(f" Database saved to {save_path}")
    
# #     def load_database(self, load_path='embeddings.npz'):
# #         """Load saved database"""
# #         data = np.load(load_path, allow_pickle=True)
# #         paths = data['paths']
# #         features = data['features']
# #         self.embeddings = {p: f for p, f in zip(paths, features)}
# #         print(f" Loaded {len(self.embeddings)} images from {load_path}")

# #     def find_duplicates(self, threshold=0.95):
# #         """
# #         Find duplicate images
        
# #         Args:
# #             threshold: Similarity threshold (0-1), higher = more strict
            
# #         Returns:
# #             duplicate_groups: List of duplicate image groups
# #         """
# #         print(f"Searching for duplicates (threshold={threshold})...")
        
# #         image_paths = list(self.embeddings.keys())
# #         features_matrix = np.array([self.embeddings[p] for p in image_paths])

# #         similarity_matrix = cosine_similarity(features_matrix)
        
# #         visited = set()
# #         duplicate_groups = []
        
# #         for i in range(len(image_paths)):
# #             if i in visited:
# #                 continue
            
# #             similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
            
# #             if len(similar_indices) > 1:
# #                 group = [image_paths[idx] for idx in similar_indices]
# #                 duplicate_groups.append(group)
# #                 visited.update(similar_indices)
        
# #         return duplicate_groups

# #     def remove_duplicates(self, duplicate_groups, keep='first'):
# #         """
# #         Remove duplicate images
        
# #         Args:
# #             duplicate_groups: Groups of duplicate images
# #             keep: 'first' (keep first image) or 'largest' (keep largest image)
# #         """
# #         deleted_count = 0
        
# #         for group in duplicate_groups:
# #             if keep == 'first':
# #                 to_keep = group[0]
# #                 to_delete = group[1:]
# #             elif keep == 'largest':
# #                 sizes = [(path, os.path.getsize(path)) for path in group]
# #                 to_keep = max(sizes, key=lambda x: x[1])[0]
# #                 to_delete = [p for p in group if p != to_keep]
            
# #             print(f"\n Duplicate group ({len(group)} images):")
# #             print(f"    Kept: {os.path.basename(to_keep)}")
            
# #             for img_path in to_delete:
# #                 try:
# #                     os.remove(img_path)
# #                     print(f"     Deleted: {os.path.basename(img_path)}")
# #                     deleted_count += 1
# #                 except Exception as e:
# #                     print(f"    Error deleting {img_path}: {e}")
        
# #         return deleted_count

# #     def classify_similar_images(self, duplicate_groups, base_folder):
# #         """
# #         Classify similar images by moving them into a new folder

# #         Args:
# #             duplicate_groups: List of duplicate image groups
# #             base_folder: Base folder where the new folders will be created
# #         """
# #         for i, group in enumerate(duplicate_groups, 1):
# #             # Create a folder for each group
# #             group_folder = os.path.join(base_folder, f"Group_{i}")
# #             os.makedirs(group_folder, exist_ok=True)

# #             print(f"\nClassifying Group {i}:")
# #             for img_path in group:
# #                 # Move each image to the new folder
# #                 new_path = os.path.join(group_folder, os.path.basename(img_path))
# #                 shutil.move(img_path, new_path)
# #                 print(f"  Moved: {os.path.basename(img_path)} to {group_folder}")


# # # Add below code to run
# # if __name__ == "__main__":
# #     # Set face_mode to True for face recognition
# #     detector = DuplicateImageDetector(face_mode=True)
    
# #     images_folder = "Image_Dataset_H"  # Update this with your folder path
# #     detector.build_database(images_folder)
# #     duplicate_groups = detector.find_duplicates(threshold=0.95)
    
# #     print(f"\n{'='*50}")
# #     print(f"Found {len(duplicate_groups)} groups of duplicate images")
# #     print(f"{'='*50}\n")
    
# #     for i, group in enumerate(duplicate_groups, 1):
# #         print(f"Group {i} ({len(group)} images):")
# #         for img_path in group:
# #             print(f"  - {img_path}")
# #         print()
    
# #     # Ask the user if they want to classify and move duplicate images
# #     user_input = input("Do you want to classify and move duplicate images into groups? (yes/no): ")
# #     if user_input.lower() == 'yes':
# #         # Call the classify_similar_images function to move duplicates to new folders
# #         detector.classify_similar_images(duplicate_groups, images_folder)
# #         print("\nImages have been classified and moved into groups.")


# import torch
# import torch.nn as nn
# import torchvision.models as models
# import torchvision.transforms as transforms
# from PIL import Image
# import numpy as np
# from sklearn.metrics.pairwise import cosine_similarity
# import os
# from collections import defaultdict
# import shutil
# import logging

# # Import DeepFace for face recognition
# from deepface import DeepFace

# # Set up logger
# logging.basicConfig(
#     level=logging.INFO,  # Set the logging level to INFO
#     format='%(asctime)s - %(levelname)s - %(message)s',  # Format the log messages
#     handlers=[
#         logging.StreamHandler(),  # Output to console
#         logging.FileHandler("duplicate_image_detector.log")  # Log to a file
#     ]
# )

# logger = logging.getLogger()

# class DuplicateImageDetector:
#     def __init__(self, model_name='resnet50', device='cuda' if torch.cuda.is_available() else 'cpu', face_mode=False):
#         """
#         Deep Learning model for detecting duplicate images
        
#         Args:
#             model_name: Model type ('resnet50', 'vgg16', 'efficientnet_b0')
#             device: 'cuda' or 'cpu'
#             face_mode: Enable face recognition instead of general image similarity
#         """

#         self.device = device
#         self.face_mode = face_mode  # Whether to use face recognition or not

#         if not face_mode:
#             self.model = self._load_model(model_name)
#             self.transform = transforms.Compose([
#                 transforms.Resize((224, 224)),
#                 transforms.ToTensor(),
#                 transforms.Normalize(mean=[0.485, 0.456, 0.406],
#                                      std=[0.229, 0.224, 0.225])
#             ])
#         else:
#             self.model = None  # No need for general CNN model in face mode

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
#             if self.face_mode:
#                 # Use DeepFace for facial recognition to extract face embeddings
#                 result = DeepFace.represent(image_path, model_name="Facenet")
#                 return np.array(result[0]["embedding"])  # DeepFace returns a list of embeddings

#             # For regular image feature extraction (non-face mode)
#             img = Image.open(image_path).convert('RGB')
#             img_tensor = self.transform(img).unsqueeze(0).to(self.device)

#             with torch.no_grad():
#                 features = self.model(img_tensor)
#                 features = features.flatten().cpu().numpy()

#             return features
#         except Exception as e:
#             logger.error(f"Error reading image {image_path}: {e}")
#             return None

#     def build_database(self, images_folder):
#         """
#         Build embeddings database for all images
        
#         Args:
#             images_folder: Folder containing images
#         """
#         logger.info("Building database...")
#         image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
#         for root, dirs, files in os.walk(images_folder):
#             for file in files:
#                 if file.lower().endswith(image_extensions):
#                     image_path = os.path.join(root, file)
#                     features = self.extract_features(image_path)
#                     if features is not None:
#                         self.embeddings[image_path] = features
#                         logger.info(f"Processed: {image_path}")
        
#         logger.info(f"Processed {len(self.embeddings)} images")

#     def save_database(self, save_path='embeddings.npz'):
#         """Save database to disk"""
#         np.savez(save_path, 
#                  paths=list(self.embeddings.keys()),
#                  features=np.array(list(self.embeddings.values())))
#         logger.info(f"Database saved to {save_path}")
    
#     def load_database(self, load_path='embeddings.npz'):
#         """Load saved database"""
#         data = np.load(load_path, allow_pickle=True)
#         paths = data['paths']
#         features = data['features']
#         self.embeddings = {p: f for p, f in zip(paths, features)}
#         logger.info(f"Loaded {len(self.embeddings)} images from {load_path}")

#     def find_duplicates(self, threshold=0.95):
#         """
#         Find duplicate images
        
#         Args:
#             threshold: Similarity threshold (0-1), higher = more strict
            
#         Returns:
#             duplicate_groups: List of duplicate image groups
#         """
#         logger.info(f"Searching for duplicates (threshold={threshold})...")
        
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
        
#         logger.info(f"Found {len(duplicate_groups)} duplicate groups.")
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
            
#             logger.info(f"Duplicate group ({len(group)} images):")
#             logger.info(f"    Kept: {os.path.basename(to_keep)}")
            
#             for img_path in to_delete:
#                 try:
#                     os.remove(img_path)
#                     logger.info(f"     Deleted: {os.path.basename(img_path)}")
#                     deleted_count += 1
#                 except Exception as e:
#                     logger.error(f"Error deleting {img_path}: {e}")
        
#         return deleted_count

#     def classify_similar_images(self, duplicate_groups, base_folder):
#         """
#         Classify similar images by moving them into a new folder

#         Args:
#             duplicate_groups: List of duplicate image groups
#             base_folder: Base folder where the new folders will be created
#         """
#         for i, group in enumerate(duplicate_groups, 1):
#             # Create a folder for each group
#             group_folder = os.path.join(base_folder, f"Group_{i}")
#             os.makedirs(group_folder, exist_ok=True)

#             logger.info(f"Classifying Group {i}:")
#             for img_path in group:
#                 # Move each image to the new folder
#                 new_path = os.path.join(group_folder, os.path.basename(img_path))
#                 shutil.move(img_path, new_path)
#                 logger.info(f"  Moved: {os.path.basename(img_path)} to {group_folder}")


# # Add below code to run
# if __name__ == "__main__":
#     # Set face_mode to True for face recognition
#     detector = DuplicateImageDetector(face_mode=True)
    
#     images_folder = "Image_Dataset_H"  # Update this with your folder path
#     detector.build_database(images_folder)
#     duplicate_groups = detector.find_duplicates(threshold=0.95)
    
#     logger.info(f"\n{'='*50}")
#     logger.info(f"Found {len(duplicate_groups)} groups of duplicate images")
#     logger.info(f"{'='*50}\n")
    
#     for i, group in enumerate(duplicate_groups, 1):
#         logger.info(f"Group {i} ({len(group)} images):")
#         for img_path in group:
#             logger.info(f"  - {img_path}")
    
#     # Ask the user if they want to classify and move duplicate images
#     user_input = input("Do you want to classify and move duplicate images into groups? (yes/no): ")
#     if user_input.lower() == 'yes':
#         # Call the classify_similar_images function to move duplicates to new folders
#         detector.classify_similar_images(duplicate_groups, images_folder)
#         logger.info("\nImages have been classified and moved into groups.")
