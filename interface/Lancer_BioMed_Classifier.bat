@echo off
cd /d "C:\Projet_VHDL\Projet_Classification_VHDL\interface"

start "" http://localhost:8501

py -3.13 -m streamlit run app.py

pause