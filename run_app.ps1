Set-Location -Path $PSScriptRoot
Write-Host "Starting Churn Intelligence Dashboard..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
