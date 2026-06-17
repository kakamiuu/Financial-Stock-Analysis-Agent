@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================
echo  金融分析报告生成智能体 - 演示模式
echo ========================================
echo.
echo Current directory: %cd%
echo.
echo [INFO] 正在启动，请稍候...
echo [INFO] 首次运行可能需要几秒钟...
echo.
python main_agent.py --demo
echo.
echo ========================================
echo [INFO] 程序运行完毕
echo ========================================
pause