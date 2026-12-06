@echo off
call .venv\Scripts\activate
python scripts\train.py --data data\processed --model both --epochs 5 --batch-size 2 --image-size 160 --workers 0
pause
