@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================
echo  金融分析报告智能体 - Web界面
echo ========================================
echo.
echo Current directory: %cd%
echo.

:: 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 未找到Python，请安装Python 3.8+
    pause
    exit /b 1
)

:: 检查gradio
python -c "import gradio" >nul 2>&1
if errorlevel 1 (
    echo [INFO] 正在安装Gradio...
    pip install gradio -i https://pypi.tuna.tsinghua.edu.cn/simple
)

echo.
echo [INFO] 启动Web界面...
echo.
echo 启动选项:
echo   1. 本地模式 (http://localhost:7860)
echo   2. 本地 + 公共分享链接 (生成 gradio.live 链接，可发给他人)
echo   3. 演示模式 (无需API密钥)
echo.
set /p choice="请选择 (1/2/3): "

if "%choice%"=="3" (
    echo [INFO] 使用演示模式启动...
    python web_interface.py --mock
) else if "%choice%"=="2" (
    echo [INFO] 使用本地+分享模式启动...
    echo [INFO] 启动后复制 gradio.live 链接发给他人即可访问
    python web_interface.py --share
) else (
    echo [INFO] 使用本地模式启动...
    python web_interface.py
)

echo.
echo ========================================
pause
