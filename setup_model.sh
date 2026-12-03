#!/usr/bin/env bash
set -euo pipefail
mkdir -p model
base=https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/resolve/3112e85dea04f0019bf01282916588e3c9dd9bc8
curl --fail --location --show-error "$base/onnx/model_int8.onnx" -o model/model.onnx
curl --fail --location --show-error "$base/tokenizer.json" -o model/tokenizer.json
curl --fail --location --show-error "$base/config.json" -o model/config.json
