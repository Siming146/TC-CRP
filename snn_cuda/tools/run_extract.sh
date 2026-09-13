#!/bin/bash
# 提取 Shiu 等 2024（果蝇全脑计算模型）的正文到 snn_cuda/docs/ref_drosophila2024.txt。
set -e
bash /mnt/e/Works/hebbevent/snn_cuda/tools/extract_pdf.sh \
  "/mnt/c/Users/EricWang/.dsh/attachments/v1/files/ab/abf14d5bad39b7dcdd5c3383a81b55590992a2fe03ab3a226a2b873dae04abf6/Shiu 等 - 2024 - A Drosophila computational brain model reveals sensorimotor processing.pdf" \
  /mnt/e/Works/hebbevent/snn_cuda/docs/ref_drosophila2024.txt
