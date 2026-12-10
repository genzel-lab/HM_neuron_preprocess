@echo off
rem Launcher for create_nwb.py on Windows.
rem Always run from the folder of this script, so relative paths work.
cd /d "%~dp0"
echo Working folder: %cd%

rem ------------------------------------------------------------------
rem  SETTINGS - change these for your own data
rem ------------------------------------------------------------------
rem Rat number of the sessions
set "rat_number=1"
rem Folder that holds the session folders
set "input_folder=nwb_data"
rem Folder that receives the .nwb files
set "output_folder=nwb_data"
rem One session folder inside input_folder (only used by the single-session call)
set "session_folder=20200914_Rat1"

rem ------------------------------------------------------------------
rem  PYTHON - EDIT THIS: full path to conda.bat of your own installation
rem  (example: C:\Users\<you>\anaconda3\condabin\conda.bat)
rem ------------------------------------------------------------------
set "CONDA_BAT=<PATH_TO_YOUR_CONDA>\condabin\conda.bat"
set "CONDA_ENV=base"
call "%CONDA_BAT%" activate %CONDA_ENV%

rem Flags: --noroot means the folders are full paths;
rem        --usecd means the folders are relative to the current folder.

rem To convert ALL sessions in input_folder, use this line instead
rem (add sess_i / sess_f to limit the range):
rem python create_nwb.py --rat_nr %rat_number% --noroot --ip "%input_folder%" --op "%output_folder%"

rem Convert one session folder:
python create_nwb.py --rat_nr %rat_number% --usecd --session_folder "%session_folder%" --ip "%input_folder%" --op "%output_folder%"

pause
