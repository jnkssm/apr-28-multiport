#!/bin/bash
# start_cluster.sh - Start multiple Ollama instances and the web GUI

# Configuration
NUM_AGENTS=${1:-10}
BASE_PORT=${2:-11434}
MODEL=${3:-llama3}
WEB_PORT=8080

echo "=================================================="
echo "Marine Port Optimization - Multi-Ollama Cluster"
echo "=================================================="
echo "Number of agents: $NUM_AGENTS"
echo "Port range: $BASE_PORT - $(($BASE_PORT + $NUM_AGENTS - 1))"
echo "Model: $MODEL"
echo "Web GUI port: $WEB_PORT"
echo "=================================================="

# Create directories for model storage
for i in $(seq 0 $(($NUM_AGENTS - 1))); do
    mkdir -p "./ollama_models/agent_$i"
done

# Start Ollama instances in background
echo "Starting Ollama instances..."
PIDS=()

for i in $(seq 0 $(($NUM_AGENTS - 1))); do
    PORT=$(($BASE_PORT + $i))
    MODEL_DIR="./ollama_models/agent_$i"
    
    echo "Starting instance $i on port $PORT..."
    
    OLLAMA_HOST="0.0.0.0:$PORT" \
    OLLAMA_MODELS="$MODEL_DIR" \
    OLLAMA_NUM_PARALLEL=2 \
    OLLAMA_FLASH_ATTENTION=1 \
    ollama serve > "ollama_$PORT.log" 2>&1 &
    
    PIDS+=($!)
    sleep 2
done

echo "All instances started. Waiting for models to load..."
sleep 5

# Pull models into each instance
echo "Pulling models..."
for i in $(seq 0 $(($NUM_AGENTS - 1))); do
    PORT=$(($BASE_PORT + $i))
    echo "Pulling $MODEL into port $PORT..."
    curl -X POST "http://localhost:$PORT/api/pull" -d "{\"name\": \"$MODEL\"}" > /dev/null 2>&1 &
done

wait

echo ""
echo "=================================================="
echo "✓ All Ollama instances are ready!"
echo "=================================================="
echo ""
echo "Now start the web GUI in another terminal:"
echo "  python web_gui.py"
echo ""
echo "Or press Ctrl+C to stop all instances"
echo ""

# Wait for user input
read -p "Press Enter to stop all instances..."

# Kill all processes
echo "Stopping all instances..."
for PID in "${PIDS[@]}"; do
    kill $PID 2>/dev/null
done

echo "Done."