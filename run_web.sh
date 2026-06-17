#!/bin/bash
# 金融分析报告智能体 - Web界面启动脚本 (Linux/Mac)

cd "$(dirname "$0")"

echo "========================================"
echo "  金融分析报告智能体 - Web界面"
echo "========================================"
echo ""
echo "Current directory: $(pwd)"
echo ""

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] 未找到Python3，请安装Python 3.8+"
    exit 1
fi

# 检查gradio
if ! python3 -c "import gradio" 2>/dev/null; then
    echo "[INFO] 正在安装Gradio..."
    pip3 install gradio -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo ""
echo "[INFO] 启动Web界面..."
echo "[INFO] 访问地址: http://localhost:7860"
echo ""
echo "启动选项:"
echo "  1. 普通模式 (需要API密钥)"
echo "  2. 演示模式 (无需API密钥)"
echo ""
read -p "请选择 (1/2): " choice

if [ "$choice" = "2" ]; then
    echo "[INFO] 使用演示模式启动..."
    python3 web_interface.py --mock
else
    echo "[INFO] 使用普通模式启动..."
    python3 web_interface.py
fi

echo ""
echo "========================================"
read -p "按回车键退出..."
