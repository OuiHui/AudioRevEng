@echo off
title Song-to-Notes
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
