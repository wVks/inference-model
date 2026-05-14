#!/usr/bin/env python3
"""
Простой тестовый скрипт для проверки работы модели.
"""
import requests
import json
import base64
import sys
from pathlib import Path

def test_http_request(image_path: str, url: str = "http://localhost:8000"):
    """Отправка HTTP запроса к Triton"""
    
    # Загружаем изображение и кодируем в base64
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()
    
    # Формируем запрос согласно Triton HTTP API
    payload = {
        "inputs": [
            {
                "name": "INPUT__0",
                "datatype": "UINT8",
                "shape": [len(image_b64)],
                "data": [image_b64]
            }
        ],
        "outputs": [{"name": "OUTPUT__0"}]
    }
    
    # Отправляем запрос
    response = requests.post(f"{url}/v2/models/resnet50/infer", json=payload)
    
    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        print(response.text)
        return
    
    result = response.json()
    outputs = result.get("outputs", [])
    
    if outputs:
        print("Success! Model responded.")
        print(f"Output shape: {outputs[0]['shape']}")
        print(f"Output datatype: {outputs[0]['datatype']}")
    else:
        print("No outputs received")

def test_grpc_request(image_path: str, url: str = "localhost:8001"):
    """Отправка gRPC запроса к Triton"""
    import grpc
    import tritonclient.grpc as grpcclient
    
    client = grpcclient.InferenceServerClient(url=url)
    
    if not client.is_model_ready("resnet50"):
        print("Model is not ready")
        return
    
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    import numpy as np
    input_data = np.array([image_data], dtype=np.uint8)
    
    inputs = [grpcclient.InferInput("INPUT__0", input_data.shape, "UINT8")]
    inputs[0].set_data_from_numpy(input_data)
    
    outputs = [grpcclient.InferRequestedOutput("OUTPUT__0")]
    
    response = client.infer(model_name="resnet50", inputs=inputs, outputs=outputs)
    
    output = response.as_numpy("OUTPUT__0")
    print(f"Success! Output shape: {output.shape}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_request.py <image_path> [http|grpc]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    protocol = sys.argv[2] if len(sys.argv) > 2 else "http"
    
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)
    
    if protocol == "http":
        test_http_request(image_path)
    else:
        test_grpc_request(image_path)