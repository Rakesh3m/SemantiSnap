import os
import pickle
import tempfile
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import models, transforms
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches
from collections import Counter

# === CONFIG ===
ROOT_FOLDER = r"C:\Users\HP\OneDrive\Desktop\images"
QUERY_IMAGE_PATH = r"C:\Users\HP\OneDrive\Desktop\images\new folder 1\download.jpeg"
OUTPUT_PKL = "resnet50_features.pkl"
EXCEL_NAME = "search_summary.xlsx"
PPT_NAME = "image_search_results.pptx"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

# === MODEL SETUP ===
print("[*] Loading pretrained ResNet50 model...")
model = models.resnet50(pretrained=True)
model.eval()
feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# === IMAGE UTILS ===
def scan_images(root_folder):
    image_list = []
    for dirpath, _, filenames in os.walk(root_folder):
        for file in filenames:
            if file.lower().endswith(VALID_EXTENSIONS):
                full_path = os.path.join(dirpath, file)
                relative_path = os.path.relpath(full_path, root_folder)
                parent_folder = os.path.basename(dirpath)
                image_list.append((file, full_path, relative_path, parent_folder))
    return image_list

def extract_feature(img_path):
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        feat = feature_extractor(img_tensor).squeeze()
        feat = F.normalize(feat, p=2, dim=0)
    return feat.numpy()

def build_db(image_list):
    features = []
    paths = []
    print(f"[*] Extracting features from {len(image_list)} images...")
    for file, full_path, rel_path, folder in tqdm(image_list):
        try:
            feat = extract_feature(full_path)
            features.append(feat)
            paths.append(full_path)
        except Exception as e:
            print(f"[!] Skipped {file}: {e}")
    return features, paths

def save_db(features, paths, output_pkl):
    with open(output_pkl, "wb") as f:
        pickle.dump((features, paths), f)
    print(f"[✓] Feature DB saved to: {output_pkl}")

def load_db(pkl_path):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

# === SEARCH ===
def search(query_path, top_k=5):
    query_feat = extract_feature(query_path).reshape(1, -1)
    features_db, paths = load_db(OUTPUT_PKL)
    features_db = np.vstack(features_db)
    sims = cosine_similarity(query_feat, features_db)[0]
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [(paths[i], sims[i]) for i in top_indices]

# === EXCEL + PLOTTING ===
def show_results_with_summary(query_path, results, save_excel=True, excel_name=EXCEL_NAME):
    folder_counts = Counter()
    result_data = []

    for path, score in results:
        folder = os.path.basename(os.path.dirname(path))
        folder_counts[folder] += 1
        result_data.append({
            "File Name": os.path.basename(path),
            "Folder": folder,
            "Similarity Score": round(score, 4),
            "Full Path": path
        })

    print("\n📊 Summary of Similar Images by Folder:")
    for folder, count in folder_counts.items():
        print(f"📁 {folder}: {count} image(s)")

    num_results = len(results)
    cols = 5
    rows = (num_results + 1 + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 4 * rows))

    plt.subplot(rows, cols, 1)
    plt.imshow(Image.open(query_path))
    plt.title("Query")
    plt.axis("off")

    for i, (path, score) in enumerate(results):
        folder = os.path.basename(os.path.dirname(path))
        img = Image.open(path)
        plt.subplot(rows, cols, i + 2)
        plt.imshow(img)
        plt.title(f"{folder}\nSim: {score:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    if save_excel:
        df_results = pd.DataFrame(result_data)
        df_summary = pd.DataFrame(folder_counts.items(), columns=["Folder", "Count"])

        with pd.ExcelWriter(excel_name) as writer:
            df_results.to_excel(writer, sheet_name="Search Results", index=False)
            df_summary.to_excel(writer, sheet_name="Folder Summary", index=False)

        print(f"✅ Excel report saved as: {excel_name}")

# === PPT UTILS ===
def get_image_format(image_path):
    try:
        with Image.open(image_path) as img:
            format_detected = img.format
            return format_detected
    except Exception as e:
        print(f"❌ Could not open '{image_path}': {e}")
        return None

def ensure_supported_format(img_path):
    supported_formats = ("JPEG", "PNG", "BMP", "GIF", "TIFF", "WMF")
    img_format = get_image_format(img_path)
    if img_format in supported_formats:
        return img_path

    try:
        with Image.open(img_path).convert("RGB") as img:
            temp_dir = tempfile.gettempdir()
            base_name = os.path.basename(img_path)
            new_filename = os.path.splitext(base_name)[0] + "_converted.png"
            new_path = os.path.join(temp_dir, new_filename)
            img.save(new_path, format="PNG")
            return new_path
    except Exception as e:
        print(f"❌ Failed to convert image {img_path}: {e}")
        return None

def rename_mpo_files(file_paths):
    renamed_files = []
    for file_path in file_paths:
        if file_path.endswith('.JPG.jpg'):
            new_file_path = file_path[:-4] + '.jpg'
            try:
                os.rename(file_path, new_file_path)
            except Exception as e:
                print(f"❌ Rename failed for {file_path}: {e}")
            renamed_files.append(new_file_path)
        else:
            renamed_files.append(file_path)
    return renamed_files

def save_to_ppt(query_path, results, output_file=PPT_NAME):
    query_path = rename_mpo_files([query_path])[0]
    results = [(rename_mpo_files([img_path])[0], score) for img_path, score in results]

    prs = Presentation()
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    slide.shapes.title.text = "Image Search Results"

    query_slide = prs.slides.add_slide(prs.slide_layouts[5])
    query_slide.shapes.title.text = "Query Image"
    query_img_path = ensure_supported_format(query_path)
    if query_img_path:
        query_slide.shapes.add_picture(query_img_path, Inches(1), Inches(2), height=Inches(3))

    for i, (img_path, score) in enumerate(results):
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = f"Result {i + 1}: Similarity {score:.2f}"
        valid_img_path = ensure_supported_format(img_path)
        if valid_img_path:
            slide.shapes.add_picture(valid_img_path, Inches(1), Inches(1.5), height=Inches(4))

    prs.save(output_file)
    print(f"✅ PPT saved as {output_file}")

# === MAIN WORKFLOW ===
if __name__ == "__main__":
    print("[*] Scanning folder for images...")
    images = scan_images(ROOT_FOLDER)

    if not images:
        print("[!] No images found in the folder.")
        exit()

    if not os.path.exists(OUTPUT_PKL):
        feats, paths = build_db(images)
        save_db(feats, paths, OUTPUT_PKL)

    print(f"[*] Searching for similar images to: {QUERY_IMAGE_PATH}")
    results = search(QUERY_IMAGE_PATH, top_k=50)

    show_results_with_summary(QUERY_IMAGE_PATH, results)
    save_to_ppt(QUERY_IMAGE_PATH, results)
