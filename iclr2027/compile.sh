#!/bin/bash
# 用法：./compile.sh <主文件名（不含.tex）>

if [ $# -ne 1 ]; then
    echo "错误：请指定主文件名（不含扩展名）"
    echo "示例：$0 main"
    exit 1
fi

filename="$1"

# 检查 .tex 文件是否存在
if [ ! -f "${filename}.tex" ]; then
    echo "错误：找不到文件 ${filename}.tex"
    exit 1
fi

# 定义 pdflatex 运行函数（遇到错误立即退出）
run_pdflatex() {
    echo "正在运行 pdflatex (第 $1 次)..."
    pdflatex -interaction=nonstopmode "${filename}.tex"
    if [ $? -ne 0 ]; then
        echo "pdflatex 在第 $1 次运行时出错，请检查日志。"
        exit 1
    fi
}

# 定义 bibtex 运行函数
run_bibtex() {
    echo "正在运行 bibtex..."
    bibtex "${filename}"
    if [ $? -ne 0 ]; then
        echo "bibtex 运行出错，请检查 .bib 文件或引用格式。"
        exit 1
    fi
}

# ---------- 执行编译链 ----------
run_pdflatex 1
run_bibtex
run_pdflatex 2
run_pdflatex 3

echo "✅ 编译成功！生成文件：${filename}.pdf"