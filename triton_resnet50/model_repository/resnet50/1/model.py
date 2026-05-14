import json
import time
import threading
from typing import List, Dict, Any

import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    
    def initialize(self, args: Dict[str, Any]) -> None:
        self.device = torch.device("cpu")
        self.model = models.resnet50(pretrained=True).to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
        self.total_time_counter = 0.0
        self.active_requests_gauge = 0
        self.metrics_lock = threading.Lock()
        
        print(f"Model loaded on {self.device}", flush=True)
    
    def execute(self, requests):
        responses = []
        batch_start_time = time.perf_counter()
        
        with self.metrics_lock:
            self.active_requests_gauge += len(requests)
        
        for request in requests:
            try:
                # Получаем входные данные
                input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT__0")
                if input_tensor is None:
                    raise ValueError("No INPUT__0 tensor found")
                
                image_data = input_tensor.as_numpy()
                
                # Преобразуем изображение
                from PIL import Image
                import io
                
                if isinstance(image_data, bytes):
                    image = Image.open(io.BytesIO(image_data)).convert('RGB')
                else:
                    image = Image.fromarray(image_data.astype('uint8')).convert('RGB')
                
                tensor = self.transform(image).unsqueeze(0).to(self.device)
                
                # Инференс
                with torch.no_grad():
                    output = self.model(tensor)
                
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                probabilities_np = probabilities.cpu().numpy()
                
                output_tensor = pb_utils.Tensor("OUTPUT__0", probabilities_np.astype(np.float32))
                
                request_time_us = (time.perf_counter() - batch_start_time) * 1_000_000
                
                with self.metrics_lock:
                    self.total_time_counter += request_time_us
                
                responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
                
            except Exception as e:
                responses.append(pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Error: {str(e)}")
                ))
        
        with self.metrics_lock:
            self.active_requests_gauge -= len(requests)
        
        return responses
    
    def finalize(self):
        print("Finalizing model", flush=True)