@echo off
cd /d "%~dp0"
echo Checking your computer... (a few seconds)
(
echo === python on PATH ===
where python
python --version
echo === py launcher ===
py -0p
echo === memory, cpu, disk ===
powershell -NoProfile -Command "$m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB; 'RAM_GB=' + [math]::Round($m,1); Get-CimInstance Win32_Processor | ForEach-Object { 'CPU=' + $_.Name + ' cores=' + $_.NumberOfCores + ' threads=' + $_.NumberOfLogicalProcessors }; 'FREE_C_GB=' + [math]::Round((Get-PSDrive C).Free/1GB,1)"
echo === gpu ===
powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | ForEach-Object { 'GPU=' + $_.Name }"
) > check_log.txt 2>&1
echo Done. This window can be closed.
