#!/bin/bash
# Запуск Performance Analyzer

MODEL_NAME="resnet50"
BATCH_SIZES=(1 4 8 16 32)
CONCURRENCY=(1 2 4 8 16)

echo "=== Performance Analyzer Tests ==="

for bs in "${BATCH_SIZES[@]}"; do
    echo "Testing batch size: $bs"
    
    perf_analyzer -m $MODEL_NAME \
        --batch-size $bs \
        --concurrency-range 1:16:2 \
        --measurement-interval 10000 \
        --latency-threshold 100 \
        -i http \
        -u localhost:8000 \
        --string-data "test" \
        --shape INPUT__0:1,3,224,224
done

echo "=== Performance Analyzer with different concurrencies ==="

for c in "${CONCURRENCY[@]}"; do
    echo "Testing concurrency: $c"
    
    perf_analyzer -m $MODEL_NAME \
        --concurrency-range $c:$c:1 \
        --measurement-interval 10000 \
        --latency-threshold 100 \
        -i http \
        -u localhost:8000
done