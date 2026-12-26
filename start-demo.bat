@echo off
title Fuerte Self-Hosted Voice AI (1-Click CRM Demo)
cd /d "%~dp0"
start "" "http://127.0.0.1:8080/crm-demo"
python -m uvicorn app:app --host 127.0.0.1 --port 8080
pause
