import os
import random
import torch
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoImageProcessor, AutoModelForImageClassification
from torch.utils.data import Dataset

# -------------------- Configuration -------------------- #
MODEL_DIR = "."  # Model files (model.safetensors, config.json / preprocessor_config.json) are here.
DATA_DIR = "TomatoData/tomato/val"  # Validation data directory.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- Load Model -------------------- #
print("Loading image processor and model...")
image_processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForImageClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()

# -------------------- Dataset Class -------------------- #
class TomatoDiseaseDataset(Dataset):
    """
    Loads images from a directory structure where each subfolder is a class.
    """
    def __init__(self, root_dir):
        self.root_dir = root_dir
        # List only directories (each directory corresponds to a class)
        self.classes = sorted([d for d in os.listdir(root_dir) 
                               if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.samples = self._load_samples()
        
    def _load_samples(self):
        samples = []
        for class_name in self.classes:
            class_path = os.path.join(self.root_dir, class_name)
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_path, img_name)
                    samples.append((img_path, self.class_to_idx[class_name]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Return the image path and its label index.
        img_path, label = self.samples[idx]
        return img_path, label

# -------------------- Helper Function to Show a Grid -------------------- #
def show_prediction_grid(dataset, sample_indices):
    """
    For a list of sample indices, run predictions and display a 3x3 grid of images.
    """
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    # Flatten axes array for easy iteration.
    axes = axes.flatten()
    
    for ax, idx in zip(axes, sample_indices):
        # Get sample
        img_path, true_label_idx = dataset[idx]
        image = Image.open(img_path).convert("RGB")
        
        # Process the image and run inference
        inputs = image_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()
        
        # Get class names
        true_class = dataset.classes[true_label_idx]
        # model.config.id2label returns a dict with keys as ints.
        pred_class = model.config.id2label.get(pred_idx, str(pred_idx))
        
        # Determine if the prediction is correct.
        correct = (true_label_idx == pred_idx)
        title_color = "green" if correct else "red"
        
        # Display the image.
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(f"True: {true_class}\nPred: {pred_class}\nConf: {confidence:.2%}",
                     color=title_color, fontsize=10)
    
    # Hide any unused subplots (if the number of samples is less than 9)
    for j in range(len(sample_indices), 9):
        axes[j].axis("off")
    
    plt.tight_layout()
    plt.show()

# -------------------- Main -------------------- #
def main():
    # Load dataset.
    dataset = TomatoDiseaseDataset(DATA_DIR)
    total_samples = len(dataset)
    print(f"Total validation images: {total_samples}")
    
    # Get a list of indices and shuffle them.
    all_indices = list(range(total_samples))
    random.shuffle(all_indices)
    
    # Break into chunks of 9.
    chunks = [all_indices[i:i+9] for i in range(0, total_samples, 9)]
    
    for chunk in chunks:
        show_prediction_grid(dataset, chunk)
        user_input = input("Press Enter to see the next grid (or type 'q' to quit): ")
        if user_input.lower() == 'q':
            break

if __name__ == "__main__":
    main()
