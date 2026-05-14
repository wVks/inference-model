FROM nvcr.io/nvidia/tritonserver:23.12-py3

# Устанавливаем torch и torchvision
RUN pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu

# Копируем модель
COPY ./model_repository /models

# Запускаем Triton
ENTRYPOINT ["tritonserver", "--model-repository=/models"]