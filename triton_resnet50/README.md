# ResNet-50 Triton Inference Server

## Описание

Проект демонстрирует запуск модели ResNet-50 (классификация изображений) на Triton Inference Server с Python backend.

## Требования

- Docker
- 4+ GB RAM

## Быстрый запуск

### 1. Сборка образа

```bash
docker build -t triton-resnet50-cpu .


Модель ResNet-50 запущена в Triton на CPU. 
При выполнении curl http://localhost:8000/v2/models/resnet50 получен ответ:

{"name":"resnet50","versions":["1"],"platform":"python","inputs":[{"name":"INPUT__0","datatype":"FP32","shape":[-1,3,224,224]}],"outputs":[{"name":"OUTPUT__0","datatype":"FP32","shape":[-1,1000]}]}

Код для запуска в README.md.