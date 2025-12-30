#!/bin/bash
# Video Transcriber - Quick Start
# Double-click to start server and open browser

cd "$(dirname "$0")"

# Check if server is already running
if curl -s http://localhost:8000 > /dev/null 2>&1; then
    echo "Server already running!"
    open http://localhost:8000
    exit 0
fi

echo "Starting Video Transcriber..."

# Activate venv and start server in background
source venv/bin/activate
python app.py &
SERVER_PID=$!

# Wait for server to start (max 30 seconds)
echo "Waiting for server to start..."
for i in {1..30}; do
    if curl -s http://localhost:8000 > /dev/null 2>&1; then
        echo "Server started!"
        open http://localhost:8000
        echo ""
        echo "Server running at http://localhost:8000"
        echo "Press Ctrl+C to stop"
        wait $SERVER_PID
        exit 0
    fi
    sleep 1
done

echo "Failed to start server"
exit 1
