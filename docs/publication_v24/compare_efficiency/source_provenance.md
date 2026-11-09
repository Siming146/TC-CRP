# 官方代码与数据来源（Phase 1 起）

> 记录拉取日期、官方 URL、提交哈希、许可。禁止第三方镜像作为数字来源。

| 名称 | 官方 URL | 提交 | 日期 | 许可 |
|---|---|---|---|---|
| ETTFS | https://github.com/CheKaiWei/ETTFS | 3bf5f2c167c734f81eb2a25459e58a3075f60ba1 | 2026-09-17 | 仓库未指定许可证；仅本地对照，不进行再分发 |
| SLTT | https://github.com/qymeng94/SLTT | 0758ecd1b7ba965769c9f1e8b1801ef26cc147b1 | 2026-09-17 | 仓库未附 LICENSE 文件；仅本地对照 |
| OTTT | https://github.com/pkuxmq/OTTT-SNN | c15d5da05eea0c48e1fa837a4f8073297006d93f | 2026-09-17 | 仓库未附 LICENSE 文件；论文指定代码地址 |
| SpikingJelly（ETTFS/SLTT 依赖） | https://github.com/fangwei123456/spikingjelly | 294133011f4897756db6d1cd4a617a00bfb8d7f8 | 2026-09-17 | Apache-2.0 |

落地目录：`third_party/ETTFS`、`third_party/SLTT`、`third_party/OTTT-SNN`、`third_party/spikingjelly`（均已被 `.gitignore` 忽略）。

## DVS128 Gesture

官方发布页：IBM Box `https://ibm.ent.box.com/s/3hiq58ww1pbbjrinh367ykfdf60xsfm8`（SpikingJelly 文档给出的 MD5：`DvsGesture.tar.gz` = `8a5c71fb11e24e5ca5b11866ca6c00a1`）。该站点不能在无登录条件下用脚本下载。下载结果见同目录 `dvs_download.json`。
