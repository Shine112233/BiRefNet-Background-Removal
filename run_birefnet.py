import os
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

print("--- Starting BiRefNet Batch Background Removal ---")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"1. Current compute device: {device}")

print("2. Loading BiRefNet model, please wait...")
model = AutoModelForImageSegmentation.from_pretrained(
    "ZhengPeng7/BiRefNet", trust_remote_code=True
)
model.to(device)
model.eval()

# Resolve FP32/FP16 data type incompatibility when running on CPU
if device == "cpu":
    model.float()

# Automatically retrieve the folder path of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))
valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# Scan images and automatically exclude existing background removal outputs
image_files = [
    f for f in os.listdir(script_dir) 
    if f.lower().endswith(valid_extensions) and not f.startswith("output_")
]

if not image_files:
    print("Error: No image files found in the directory!")
    exit()

print(f"3. Found {len(image_files)} image(s). Processing...\n")

transform_image = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

for idx, file_name in enumerate(image_files, 1):
    output_name = f"output_{os.path.splitext(file_name)[0]}.png"
    output_path = os.path.join(script_dir, output_name)
    
    # Check if the output file already exists; skip if present
    if os.path.exists(output_path):
        print(f"[{idx}/{len(image_files)}] Skipped: {file_name} ({output_name} already exists)")
        continue

    image_path = os.path.join(script_dir, file_name)
    print(f"[{idx}/{len(image_files)}] Processing: {file_name} ...")
    
    try:
        orig_image = Image.open(image_path).convert("RGB")
        w, h = orig_image.size

        input_images = transform_image(orig_image).unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(input_images)[-1].sigmoid().cpu()

        pred = preds[0].squeeze()
        mask = transforms.ToPILImage()(pred).resize((w, h))

        foreground = orig_image.copy()
        foreground.putalpha(mask)
        foreground.save(output_path)
        print(f"   └─ Saved as: {output_name}\n")
    except Exception as e:
        print(f"   └─ Processing failed: {e}\n")

print("4. All images processed successfully!")