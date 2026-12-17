
@echo off
title Simulation du classificateur VHDL

cd /d "%~dp0"

echo ========================================
echo       COMPILATION ET SIMULATION
echo ========================================

echo.
echo [1/3] Compilation du classificateur...
ghdl -a --std=08 vhdl\classificateur.vhd
if errorlevel 1 goto erreur

echo.
echo [2/3] Compilation du testbench...
ghdl -a --std=08 vhdl\tb_classificateur.vhd
if errorlevel 1 goto erreur

echo.
echo [3/3] Simulation...
ghdl -e --std=08 tb_classificateur
if errorlevel 1 goto erreur

ghdl -r --std=08 tb_classificateur --vcd=simulation\classificateur.vcd
if errorlevel 1 goto erreur

echo.
echo ========================================
echo       SIMULATION TERMINEE
echo ========================================
echo.
echo Fichier VCD genere dans simulation\
pause
exit /b 0

:erreur
echo.
echo ERREUR : Une etape a echoue.
pause
exit /b 1
