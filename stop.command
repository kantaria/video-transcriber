#!/bin/bash
# Stop Video Transcriber server

echo "Stopping Video Transcriber..."

# Find and kill the server process
pkill -f "python.*app.py" 2>/dev/null

if [ $? -eq 0 ]; then
    echo "Server stopped!"
else
    echo "Server was not running"
fi
