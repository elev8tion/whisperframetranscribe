#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
echo ""
echo "  Starting Whisper Transcriber..."
echo "  Opening http://localhost:5000"
echo "  Press Ctrl+C to stop"
echo ""
open http://localhost:5000 &
python app.py
