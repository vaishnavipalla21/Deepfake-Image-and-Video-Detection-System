@echo off
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete.
echo For NVIDIA GPU acceleration, install the CUDA-enabled PyTorch command from https://pytorch.org/get-started/locally/
echo Then read README.md for dataset preparation, training and Streamlit launch.
pause
