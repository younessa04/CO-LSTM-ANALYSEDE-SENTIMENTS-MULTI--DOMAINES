@echo off
cd /d "%~dp0"
echo Demarrage de l'interface CO-LSTM Neural Sentiment Intelligence (100%% Sans Transformer)...
start "" http://127.0.0.1:8000
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
