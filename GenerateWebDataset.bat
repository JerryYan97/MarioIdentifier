@echo off
setlocal

rem Run from the project root using Python on PATH with Pillow installed.
rem The default output is data\webdataset; this folder must not already exist.
rem Raw images and data\manifest.json are not modified.
rem Pass --output PATH to choose a different output directory.
rem Images are converted to RGB PNG, which can take substantial time and disk space.

pushd "%~dp0" || exit /b 1
python ".\Tools\ExportWebDataset.py" %*
set "export_exit_code=%errorlevel%"
popd
exit /b %export_exit_code%
