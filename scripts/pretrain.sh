#!/bin/bash
# pretrain.sh
# Config-driven wrapper to run enviGraph or enviFormer pretraining.
# Usage: ./scripts/pretrain.sh configs/envigraph/pretrain_synthetic.json

set -e

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 config_file"
    echo "Pass the intended pretraining config explicitly (e.g. configs/envigraph/pretrain_synthetic.json)."
    exit 2
fi

CONFIG_FILE=$(python3 scripts/parse_config.py "$1" pretraining resolve_path)
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file $CONFIG_FILE not found."
    exit 1
fi

echo "Using config file: $CONFIG_FILE"
mkdir -p results

MODEL_NAME=$(python3 scripts/parse_config.py "$CONFIG_FILE" pretraining get_model_name)
ROUTE_MODEL_NAME=$(python3 scripts/parse_config.py "$CONFIG_FILE" pretraining get_route_model_name)

echo "Detected model: $MODEL_NAME"
echo "Routed implementation: $ROUTE_MODEL_NAME"

if [ "$ROUTE_MODEL_NAME" = "enviGraph" ]; then
    MODULE="envigraph.scripts.pretrain_envigraph"
elif [ "$ROUTE_MODEL_NAME" = "EnviFormerModel" ]; then
    MODULE="envigraph.scripts.pretrain_enviformer"
else
    echo "Error: Unsupported model '$ROUTE_MODEL_NAME' in config."
    echo "Supported models: enviGraph (EnviGraphModel / enviGraphFormer / Graph2SMILESOriginal), EnviFormerModel"
    exit 1
fi

echo "Running python3 -m $MODULE..."
python3 -u scripts/parse_config.py "$CONFIG_FILE" pretraining run "$MODULE"
echo "Pretraining complete."
