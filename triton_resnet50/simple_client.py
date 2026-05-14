import requests
import json
import numpy as np
from PIL import Image
import sys

img_path = sys.argv[1]

img = Image.open(img_path).convert('RGB').resize((224, 224))
img_array = np.array(img, dtype=np.float32) / 255.0
img_array = np.transpose(img_array, (2, 0, 1))
img_array = np.expand_dims(img_array, axis=0)  # (1, 3, 224, 224)

print(f"Shape: {img_array.shape}")

payload = {
    "inputs": [{
        "name": "INPUT__0",
        "datatype": "FP32",
        "shape": [1, 3, 224, 224],
        "data": img_array.flatten().tolist()
    }]
}

resp = requests.post("http://localhost:8000/v2/models/resnet50/infer", json=payload)
print(f"Status: {resp.status_code}")
if resp.status_code == 200:
    result = resp.json()
    output = result["outputs"][0]["data"]
    probs = np.array(output).reshape(1000)
    top5 = np.argsort(probs)[-5:][::-1]
    print("Top-5 predictions:")
    for i, idx in enumerate(top5):
        print(f"  {i+1}. class {idx}: {probs[idx]:.4f}")
else:
    print(resp.text)