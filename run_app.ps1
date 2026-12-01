# One-click launcher for the bank attrition dashboard (unofficial demo, synthetic data).
# Usage (from this folder):   .\run_app.ps1            -> builds the data if missing, then opens the app
#                             .\run_app.ps1 -Rebuild   -> regenerates the synthetic data from scratch first
param([switch]$Rebuild)
Set-Location $PSScriptRoot

if ($Rebuild -or -not (Test-Path "data\bank_raw.db")) {
    Write-Host "Generating 1,000 synthetic customers..." -ForegroundColor Yellow
    python generate_bank_data.py
}
if ($Rebuild -or -not (Test-Path "data\bank_clean.db")) {
    Write-Host "Cleaning data and building the clean database..." -ForegroundColor Yellow
    python build_clean_db.py
}
if (-not (Test-Path ".streamlit\secrets.toml")) {
    Write-Host "No .streamlit\secrets.toml found - the dashboard works, but the AI chat needs GEMINI_API_KEY." -ForegroundColor Red
}
Write-Host "Starting the dashboard on http://localhost:8502 ..." -ForegroundColor Green
# localhost only: nobody else on your Wi-Fi can open the app (protects your Gemini quota)
python -m streamlit run app.py --server.address localhost --server.port 8502 --server.headless false
