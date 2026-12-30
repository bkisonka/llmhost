# llmhost

[![ALT Linux Sisyphus 软件包](https://repology.org/badge/version-for-repo/altsisyphus/package:llmhost.svg)](https://packages.altlinux.org/en/sisyphus/srpms/llmhost/)

> 其他语言：[Русский](../README.md) · [English](README.en.md) · [Português (BR)](README.pt-br.md)

llmhost 用于在 Linux 操作系统下、在您的计算机上本地运行神经网络模型：大语言模型（LLM）与图像生成。它保障私密性，并支持在离线（自治）环境中工作。它是文本模型引擎 llama.cpp 与 anorthite 以及图像引擎 sd-server（基于 stable-diffusion.cpp）的封装：借助经过优化、自动计算的启动参数，实现系统资源的最充分利用，并显著提升生成速度。

应用由两部分组成。`llmhostd` 是后台服务（守护进程）：它负责启动模型并监控显卡显存。`lhctl` 是带有全屏文本模式的控制台界面：通过它管理应用的运行、参数与引擎，并创建访问 API 的令牌。

直接执行模型计算的是引擎——一个由 llmhost 负责启动和停止的独立程序。文本模型使用官方构建、未做任何修改的 [llama.cpp](https://github.com/ggml-org/llama.cpp)，以及第二个引擎 anorthite——basalt 的深度分支，在旧显卡支持上超越原项目；图像生成使用 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)，由应用以一条命令自行安装（`lhctl engine install sd`）。

![lhctl 0.9.0-beta 主界面：模型注册表、显卡与画师状态、快捷键栏](tui-main-0.9.0-beta.png)

## 目录

- [核心功能](#核心功能)
- [安装](#安装)
  - [ALT Linux Sisyphus 仓库中的软件包](#alt-linux-sisyphus-仓库中的软件包)
  - [Debian 和 Ubuntu 的软件包](#debian-和-ubuntu-的软件包)
  - [从零开始的首次运行](#从零开始的首次运行)
- [从源码构建与 systemd 服务](#从源码构建与-systemd-服务)
- [lhctl：简要参考](#lhctl简要参考)
- [模型生命周期：加载、驻留、卸载](#模型生命周期加载驻留卸载)
- [同时服务多个模型](#同时服务多个模型)
- [由守护进程编排（harness）](#由守护进程编排harness)
- [多 GPU 配置](#多-gpu-配置)
- [添加与删除模型](#添加与删除模型)
- [引擎：llama.cpp 与 anorthite](#引擎llamacpp-与-anorthite)
- [图像：画师目录](#图像画师目录)
- [按模型覆盖参数](#按模型覆盖参数)
- [调度器的自适应与显存余量](#调度器的自适应与显存余量)
- [自动选取参数](#自动选取参数)
- [接入客户端应用](#接入客户端应用)
- [设置：llmhost.conf](#设置llmhostconf)
  - [从实验性引擎回退](#从实验性引擎回退)
- [面向 Prometheus 的指标](#面向-prometheus-的指标)
- [故障排查](#故障排查)
- [文档](#文档)
- [许可证](#许可证)

---

## 核心功能

- **统一的 LLM 访问接口。** 客户端配置为 BaseURL `http://127.0.0.1:7330/v1`。访问令牌——即 API 密钥——在 `lhctl` 的全屏界面中创建和管理。无论选择哪个模型，BaseURL 与令牌都保持不变。
- **同时容纳多个模型。** 显存（VRAM）中可以同时存在多个模型——默认不超过两个，例如一个对话模型和一个文档检索模型。每个请求按名称选择模型。如果新模型没有足够的空间，则卸载最久未被访问的模型；对它的下一个请求会将其重新加载。
- **多 GPU 配置。** 模型放置在能够完整容纳它的最快的显卡上。如果加载时该卡空闲显存不足，则选用下一张有足够空间的卡。任何一张卡都容纳不下的模型会分布到所有卡上。MoE 模型（mixture of experts，即“专家混合”）在空间不足时，专家部分放置在内存中。
- **带提示信息的 Hugging Face 目录。** 可以直接在 `lhctl` 中搜索模型——使用 `search` 命令或全屏模式。在下载之前就能看到模型能否放进您的显卡、将获得多大的上下文，即一次请求能够计入多少文本。目录会为每个模型推荐量化版本——权重被压缩到较低精度的变体。下载开始之前会先打印体积清单——逐行列出最终大小，且发生在下载第一个字节之前；如果与模型一同下载附加组件（MTP 模块和视觉投影），程序会询问是否需要它们，回答 n 则只下载模型文件。中断的下载会从停止处继续，进行中的下载可随时停止（`lhctl pull stop` 或界面中的 `Ctrl-X`）：部分下载的文件会保留，重试时继续下载。已下载文件的完整性通过 SHA256 算法校验。
- **第二个文本引擎 anorthite。** 由一条命令安装（`lhctl engine install anorthite`），或在首次运行时选择。模型是内置目录中的 `.basalt` 包：在下载任何内容之前，探测就会显示该包是否能装进您的显卡、以多大的上下文运行。已加载的包通过与 llama.cpp 模型相同的 OpenAI 兼容路由提供服务。空闲时模型释放显存但保留对话：第一个请求会继续这段对话。详见「引擎：llama.cpp 与 basalt」一节。
- **图像生成。** 第二个引擎 sd-server 以一条命令安装（`lhctl engine install sd`）。根据文字描述作图的模型——在程序中称为画师——从内置目录（`lhctl image pull z-image-turbo`）或文件按约定文件夹摆放的任意 Hugging Face 仓库下载。模型的全部三个组件（diffusion 模型、文本编码器和 VAE）自动归入各自的类别，多个画师共用的组件只下载一次。生成与基于参考图的编辑通过 OpenAI 兼容路由 `/v1/images/generations` 和 `/v1/images/edits` 完成。画师运行在自己的显卡上（`image-gpu`），与语言模型共享显存，且不会挤占占用中的模型。详见“图像：画师目录”一节。
- **针对您的硬件自动选取参数。** 在启动模型之前，llmhost 会自行选择上下文大小、KV 缓存（注意力缓存：它保存对已读文本的处理结果，并随上下文增长）的压缩程度，以及大型 MoE 模型在各卡上的布局。自动配置通常给出最优参数。手动配置模式通过参数 `auto-params = false` 开启——之后其余参数通过 `lhctl` 设置。
- **投机解码。** 投机解码加速生成：辅助模型——草稿模型——一次提出多个后续 token，主模型在一个过程中完成验证。原生 MTP 模块（multi-token prediction，即“多 token 预测”）与内置于模型的 nextn 层（Qwen3.6、GLM）无需配置即可启用。`lhctl pull` 在下载所选量化的同时，若仓库中存在配套的 MTP 模块与视觉投影（mmproj 模块，它让语言模型能够理解图像），会一并下载；在多个 MTP 变体中，选取与主模型相同的量化类别。投机解码在模型卡片中通过键 `mtp-mode = off/on/auto` 开启和关闭。
- **思考模式的控制。** 思考模式（thinking）——模型在给出最终回答前的思考过程——按模型单独设置：命令 `lhctl thinking <模型> auto|on|off` 或全屏界面卡片中的 T 键。该模式以 `--reasoning` 标志传给引擎；值为 `auto` 时，引擎根据请求模板自行决定。
- **高精度模式 precision-first。** 对于代理式工作（连续多步调用模型的程序），一条命令即可开启该模式：`lhctl precision <模型> on`（卡片中的 P 键或请求 `POST /v0/models/precision`）。在此模式下，注意力缓存强制以完整 f16 格式保存（用户显式设置的 `cache-type` 仍然优先），思考模式开启，上下文溢出返回带说明的错误 400，而不是悄悄改写对话历史，模型在显存中的驻留时间加倍。该模式与思考模式对称联动：以同一次配置写入同时开启两者，而关闭思考模式也会关闭精度模式。
- **命名状态检查点。** 模型槽位——一个对话的上下文连同已计算的缓存——可以按名称保存，并随时返回：`POST/GET/DELETE /v0/models/checkpoint` 或请求中的 `X-Llmhost-Restore: <名称>` 头。不带头部时，恢复自动进行：依据对话开头的匹配（消息前缀的哈希）。快照不会被消耗，也不会自行删除——只有显式请求才会移除它。处理长文档时，每次回到对话不再需要为重复处理提示词付出代价。
- **基于真实测量的自调优。** 调度器——守护进程中负责计算加载参数的部分——从实际流量中学习：测得的速度连同实际上下文长度一起写入模型配置档案；空闲时，调度器自行尝试相邻的 MoE 缓存大小，并保留最好的一个。更快但回答更差的方案不会被采纳：在同一个空闲时间内，模型会完成小型检验任务（在上下文中查找事实、使用工具、编写代码），其回答会与当前回答进行比较；如果配置了验证器模型，还要求与其回答一致。调优进度可在模型卡片和 `/v0/metrics`（`llmhost_loop_*`）中查看。
- **显存驻留。** 无人访问的模型会在空闲 15 分钟后从显存卸载；驻留时间可在设置中指定。通过 API 发给模型的第一个请求会将其重新加载。
- **指标。** `/v0/metrics` 以 Prometheus 格式输出指标：请求、错误、token 数、生成速度、各卡显存，以及按模型采集的引擎自身读数——解码（生成 token）与预填充（处理提示词）的速度、草稿 token 的接收比例——取自运行中的进程。`lhctl metrics -w` 与全屏界面的指标屏（`m` 键）以表格和图表展示它们。
- **封闭的 API。** 与许多同类应用不同，本地 API 要求个人访问令牌。同一台计算机上的无关程序无法在您不知情的情况下使用模型。这样做是为了让机器资源只在您的控制之下消耗。

---

## 安装

**透明路径（推荐）。** 在启动任何内容之前，先校验并审阅发行版归档；安装过程不使用网络。从发行版页面下载三个文件（请在该页面上核对版本是否符合预期，或在地址中填入具体标签）：

```bash
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/llmhost-0.9.0-beta-linux-x64.tar.gz
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/llmhost-0.9.0-beta-linux-x64.tar.gz.sha256
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/install.sh
sha256sum -c llmhost-0.9.0-beta-linux-x64.tar.gz.sha256
```

随后解压归档，审阅安装器并从解压出的目录中运行——它会自行发现旁边的发行版文件，不会重复下载：

```bash
tar -xzf llmhost-0.9.0-beta-linux-x64.tar.gz && cd llmhost-0.9.0-beta-linux-x64
less install.sh    # 安装所做的就是文件开头描述的内容
sh install.sh
```

**发行版签名。** 发行版全部文件的校验和汇总在一个 `SHA256SUMS` 文件中，由开发者的密钥签名（工具 minisign）；项目的公开密钥发布在发行版页面上。

项目公开密钥（minisign）：

```
untrusted comment: minisign public key C2BF158FB5BADF63
RWRj37q1jxW/wqMo9z+8YoVkJlGZB/W60VuCf+1olgrmBR4Ljt5b5faI
````SHA256SUMS` 与 `SHA256SUMS.minisig` 文件随其余文件一起下载，并在安装之前校验：

```bash
minisign -Vm SHA256SUMS -p llmhost.pub
sha256sum -c SHA256SUMS
```

**快速路径**——一条命令立即下载并运行安装器：

```bash
curl -fsSL https://github.com/bkisonka/llmhost/releases/latest/download/install.sh | sh
```

Debian 和 Ubuntu 提供软件包——安装方式见下方「Debian 和 Ubuntu 的软件包」小节；ALT Linux 则有 Sisyphus 仓库的软件包。

**Debian 和 Ubuntu 的软件包**：`sudo dpkg -i llmhost_0.9.0-beta_amd64.deb` 将 `llmhostd` 与 `lhctl` 安装到 `/usr/lib/llmhost` 和 `/usr/bin`（符号链接）；服务注册由会话所有者执行——`/usr/share/llmhost/install-systemd.sh`。应用数据仍在用户主目录中。

两种路径下安装器的行为一致：它会询问模型目录并给出默认路径，然后把答案写入配置文件 `llmhost.conf`；也可以不经询问、用标志 `--models-dir 路径` 直接指定目录。随后它会校验归档完整性，把 `llmhostd`、`lhctl` 和各引擎清单安装到 `~/.local/lib/llmhost`，在 `~/.local/bin` 创建符号链接 `lhctl`（该目录包含在 `PATH` 中），注册并启动 systemd 服务。**无需 root，也不使用 sudo**：一切保留在家目录内，服务注册为 systemd **用户**单元，数据存于 `~/.local/share/llmhost`。可执行文件为静态构建；系统中需具备 `curl`、`tar`、`sha256sum` 和 systemd。安装时不下载引擎：首次运行 `lhctl`（全屏界面）会提供选择——llama.cpp、basalt 或两者。basalt 是本应用的第二个文本引擎：其自有目录的 `.basalt` 包，与 llama.cpp 的 gguf 模型并存（见下方「引擎：llama.cpp 与 basalt」一节）。

**发行版——Ubuntu。** 开发与测试均在 Ubuntu 上进行；不保证其他发行版的完整可用性——未在其上进行测试。

### ALT Linux Sisyphus 仓库中的软件包

ALT Linux 用户可以从该发行版的滚动软件包仓库 Sisyphus 安装本应用。软件包基于与 GitHub 发行版相同的源代码构建，由 ALT Linux 的软件包维护者构建并维护，因此版本可能落后于最新发行版。软件包将可执行文件 `llmhostd` 与 `lhctl` 安装到 `/usr/bin`，安装 `lhctl` 的 bash 补全，并把服务注册为 systemd **用户**单元。引擎不包含在软件包中——应用会自行安装它们，首次运行 `lhctl`（全屏界面）会提供选择：llama.cpp / basalt / 两者；图像引擎按需安装（`lhctl engine install sd`）。

安装使用 ALT Linux 的标准软件包工具完成：

```bash
apt-get update && apt-get install llmhost
```

安装后需要启用并启动服务——软件包不会自动完成：

```bash
systemctl --user daemon-reload
systemctl --user enable --now llmhostd
```

更新随系统更新一同到来。数据目录与一条命令安装时相同——`~/.local/share/llmhost`，因此模型、设置和积累的测量数据在两种安装方式之间无需任何操作即可迁移。

### Debian 和 Ubuntu 的软件包

每个发行版都附带软件包 `llmhost_<版本>_amd64.deb`（项目发行版页面）。它将可执行文件 `llmhostd` 与 `lhctl` 安装到 `/usr/lib/llmhost`，将符号链接 `lhctl` 安装到 `/usr/bin`，并安装各引擎清单；安装需要 root 权限：

```bash
sudo dpkg -i llmhost_0.9.0-beta_amd64.deb
```

应用仍然是面向用户的应用：数据与配置位于 `~/.local/share/llmhost`，systemd 服务由计算机的所有者在自己的会话中注册，命令为

```bash
/usr/share/llmhost/install-systemd.sh
```

首次运行 `lhctl` 会提供引擎选择（llama.cpp、anorthite 或两者），图像引擎按需安装（`lhctl engine install sd`）。更新即以同一命令 `dpkg -i` 安装新版本的软件包（最好先停止服务：`systemctl --user stop llmhostd`）；移除软件包为 `sudo dpkg -r llmhost`——用户数据不受影响。

### 从零开始的首次运行

```bash
lhctl status                  # 服务已由安装器启动
lhctl pull qwen3              # 模型：量化会根据您的显卡自动选择
lhctl chat qwen3 "你好！"     # 对话
lhctl                         # 全屏界面（模型注册表、目录、聊天）
```

Web 界面在浏览器中通过 Control API 地址打开——`http://127.0.0.1:7331/`：与全屏界面相同的分区（模型、引擎、目录、聊天、令牌、设置）。它只请求一次访问令牌并保存在浏览器中。

## 从源码构建与 systemd 服务

```bash
cmake -S . -B build-linux && cmake --build build-linux -j$(nproc)
LH_LOG_STDERR=1 ./build-linux/llmhostd      # 前台运行
./build-linux/lhctl status                  # 另一个终端
```

**作为服务运行**（主要方式）：systemd 用户单元由脚本 `scripts/install-systemd.sh` 安装。它写入 `~/.config/systemd/user/llmhostd.service` 并执行 `enable --now`。之后：

```bash
systemctl --user status llmhostd
systemctl --user restart llmhostd   # 修改 llmhost.conf 中的端口后
journalctl --user -u llmhostd -f    # 实时日志
loginctl enable-linger              # 无需登录、机器启动时即运行服务
```

单元中设置了 `Restart=always`，因此守护进程始终处于服务的管理之下：即使是正常退出（`lhctl quit`、SIGTERM），systemd 也将其视为故障，并在两秒后再次启动它。有意停止守护进程只能通过命令 `systemctl --user stop llmhostd`。不建议通过 setsid 或 nohup 手动启动可执行文件：进程会脱离服务的管理。

`KillMode=control-group` 表示停止服务会同时终止守护进程和由它启动的所有 llama-server 进程。如果守护进程在 systemd 之外异常终止，遗留的进程会在它下次启动时被终止；日志中与之对应的是 `orphan:` 行。

发行归档由脚本 `scripts/package_release.sh [版本]` 构建：先执行静态构建与单元测试，然后在 `dist/` 中生成归档 `llmhost-<ver>-linux-x64.tar.gz`、校验和文件以及发布页所需材料。

---

## lhctl：简要参考

`lhctl` 是 Control API 的控制台客户端：它使用与守护进程相同的密钥和相同的数据目录。不带参数调用时，它会打开全屏界面。

```bash
lhctl                            全屏界面：模型注册表、各卡显存、
                                 目录、聊天、令牌
lhctl status                     仪表盘：各卡显存占用情况、模型；
                                 -w 实时刷新
lhctl models [--raw]             模型注册表；--raw 按行列出标识符
lhctl search qwen3               搜索 Hugging Face 目录：大小、VRAM 估算、
                                 能否放进您的显卡（→ lhctl pull）
lhctl pull qwen3                 按名称下载模型：量化自动匹配您的显卡
                                 （如有 mmproj 与 MTP 模块则一并下载；下载前
                                 会先显示体积清单）
lhctl pull stop                  停止进行中的下载：部分下载的文件保留，
                                 再次 pull 时继续下载
lhctl chat qwen3                 终端对话（流式输出，/bye 退出）
lhctl chat qwen3 "问题"          一问——一答（供脚本使用）
lhctl bench                      在模型上测量各引擎构建
lhctl engine                     引擎：固定版本、构建、状态
lhctl engine update              新的 llama.cpp 发行版：固定版本并安装
lhctl engine install cuda12      （重新）安装固定版本的构建
lhctl engine use cuda12          显式选择运行的构建（auto 按硬件）
lhctl engine install anorthite   安装第二个文本引擎 anorthite
                                 （basalt 的深度分支；需要 CUDA 13 的 cuBLAS）
lhctl load Qwen3-0.6B-Q8_0       加载（注册表中的名称或 .gguf 路径）
lhctl show Qwen3-0.6B-Q8_0       模型卡片：架构、量化、上下文
lhctl ctx qwen3 32768            手动设置模型上下文（auto 取消）
lhctl gpu qwen3 1                将模型固定到显卡（auto 取消）
lhctl precision qwen3 on         模型高精度模式：KV f16 与思考模式，
                                 以带说明的错误 400 取代悄悄改写历史
lhctl set                        [general] 键表并写入配置
lhctl tokens add rag2            命名的 /v1 令牌（rm 撤销）
lhctl rm Qwen3-0.6B-Q8_0         永久删除模型（连同相关文件；会请求
                                 确认，--yes 免询问）
lhctl image                      图像生成：状态与画师目录
lhctl image pull z-image-turbo   下载画师（不带名称——内置列表；
                                  或 org/repo，含 recipes/ 与按文件夹摆放的文件）
lhctl image rm z-image-turbo     从磁盘删除画师（已加载的模型由守护
                                  进程自行停止；--yes 免询问）
lhctl image load z-image-turbo   加载画师（unload 停止）；
                                  请求经 OpenAI 端口的 /v1/images/* 进行
lhctl unload [模型]              卸载一个模型（不带名称则全部）；
                                 --force 对占用中的模型强制执行：
                                 中断其所有生成，对所有客户端生效
lhctl mtp qwen3 off              模型投机解码：auto / on / off（同 lhctl ctx）
lhctl thinking qwen3 off         模型思考模式：auto / on / off
lhctl vision qwen3 off           vision 模式：auto（按名称匹配投影）/ off
lhctl cache-type qwen3 f16       KV 缓存类别：auto（由规划器决定）/ f16 / q8_0 / q4_0
lhctl draft-n-max qwen3 auto     投机解码草稿深度：auto——自动调节
lhctl probe anorthite <模型>     basalt 包的空载探测：能否装进您的显卡、
                                 以多大的上下文
lhctl vram anorthite 2048        basalt 模型为邻居释放的空闲显存预留
                                 （auto——恢复常规预留）
lhctl wake anorthite             将 basalt 模型恢复到工作状态
                                 （通常在请求到来时自动发生）
lhctl metrics -w 2               按模型的引擎指标（图表；不带 -w 为单次快照）
lhctl quit                       终止守护进程
```

**全屏界面。** 方向键与 PgUp/PgDn 在模型列表中移动选择，数据每秒刷新一次，退出时终端恢复原状。主要按键：

- `Enter` 或 `F3`——模型卡片：架构、量化、上下文；`C` 手动设置上下文，`G` 固定显卡，`M` 切换投机解码模式，`S` 打开 basalt 模型的设置；对已加载的模型，卡片还会显示引擎的实际启动参数。
- `F2`——已加载模型的详细状态（包括 basalt 模型）：各层及其布局、草稿模型、KV 缓存。
- `F4`——与模型聊天；`F5`——加载所选模型；`F6`——访问令牌；`F7`——模型目录：先选引擎，然后对所有引擎都是同一个界面——模型列表与变体表（llama.cpp——量化，basalt——带探测结论的模型包，sd——带插槽的绘画模型）；`F9`——引擎：全部引擎的列表，含所选引擎的操作。
- `F8`——卸载所选模型（如果它正在生成，界面会请求确认强制停止）；`Ctrl-U`——卸载全部模型。
- `i`——图像分区：画师及其加载、下载与删除；`m`——指标屏（解码与预填充速度、草稿 token 接收比例——以表格和图表展示）。
- `Ctrl-D`——从磁盘删除模型；`Ctrl-X`——停止进行中的下载（在任何屏幕）。

**自动补全**（bash）：把 `source <(lhctl completion bash)` 加入 `~/.bashrc`——此后 `lhctl load <TAB>` 会列出注册表中的标识符。

**密钥与端口的确定。** 令牌取自数据目录（`~/.local/share/llmhost`）中的 `token.txt`。控制端口默认为 7331。两个值都可以用标志 `--token` 和 `--port` 或变量 `LHCTL_TOKEN` 和 `LHCTL_PORT` 覆盖。应答输出到 stdout，错误只输出到 stderr。供脚本使用的退出码：**0**——成功，**1**——服务器不可达，**2**——令牌错误（401），**3**——请求错误（404/500），**4**——参数错误。

---

## 模型生命周期：加载、驻留、卸载

- **加载**只需数秒；模型状态与已占用的显存由 `lhctl status` 和 `/v0/status` 显示。
- **显存驻留。** 如果超过 `unload-after-min` 分钟（默认十五分钟）没有对模型的访问，它会自动从显存卸载。对客户端这是不可察觉的：第一个请求会重新加载它，回答只延迟数秒到达。每次卸载都记录在日志中。
- **客户端取消请求会终止生成。** 如果客户端断开连接（在应用中取消任务、关闭标签页），守护进程会察觉并停止已无必要的生成：模型不再为被放弃的请求浪费时间，槽位立即释放。该事件记录在日志中，并由指标 `client_gone`（`GET /v0/metrics`）统计。
- **手动卸载**——`lhctl unload` 或 `F8` 键：显存立即释放，模型的选择保持不变。正在生成的模型未经明确决定不会被卸载——请求会得到带说明的拒绝。强制停止（`lhctl unload <模型> --force`；全屏界面中为按 `F8` 后确认）会中断它的所有生成，对所有客户端生效。
- 显存不足或文件损坏时，日志中会出现相应记录，模型在注册表中获得 `failed` 标记。如果模型无法完整容纳，调度器会在启动前自动降低参数，并记录具体改动了什么。

---

## 同时服务多个模型

守护进程**同时持有多个模型**——数量由 `models-max` 决定（默认 2；`1` 表示只持有一个模型，`0` 表示不设上限），并以显存能容纳的为限。每个模型的参数单独计算。

- **加载第二个模型——两个模型都驻留在显存中。** 状态在 `lhctl status` 和 `lhctl models` 中可见。
- **空间不足时，卸载最久未被访问的空闲模型。** 该事件记录在日志中。被卸载的模型由下一个请求重新加载。
- **每个请求自行选择模型。** 在 OpenAI 请求中这是字段 `model`。名称列表由 `GET /v1/models` 和 `lhctl models --raw` 返回。字段为空时，由最后加载的模型应答。
- **并行请求。** 一个模型可以同时服务多个客户端。键 `parallel`（默认 1）设定并发请求的数量。模型的上下文在它们之间平均分配，内存预算会重新计算，以保证全部容纳。
- **嵌入模型**（文本的向量表示）。BERT 一类家族（nomic-embed、bge、e5、gte）按架构识别；调用通过 `/v1/embeddings` 执行。它们不参与聊天。

---

## 由守护进程编排（harness）

守护进程以 harness 模式运行：加载哪个模型、放到哪张卡、何时加载——这些决定由守护进程而非引擎作出。显存中的每个模型运行**独立的** llama-server 进程，而内置代理——接收客户端请求并转发给引擎进程的服务器——按字段 `model` 分发请求。

之所以这样选择，是因为 llama.cpp 的内置路由器随发行版而变化，每次更新引擎都需要重新验证其行为。在 harness 模式下，引擎可以替换为新版本而不改变守护进程的逻辑：布局计划、空闲模型的卸载、投机解码、图像处理和手动上下文都保持不变。

多用户规则：

- **占用中的模型不会被卸载。** 只要生成仍在进行，无论其他请求来自何处，模型都不会被触及。对占用中的模型，`lhctl unload` 和 `POST /v0/unload` 返回带说明的拒绝。例外只有一个且是显式的：携带 `"force": true` 的 `POST /v0/unload`（或 `lhctl unload <模型> --force`）会强制卸载模型，中断它的所有生成，对所有客户端生效。
- **空间不足时，只卸载未被占用的模型。** 如果新模型的内存不够，守护进程会卸载空闲模型并加载新模型。
- **如果显存被占用中的模型持有，请求会等待。** 请求进入队列，一旦其中一个模型完成工作并被卸载，即被执行。如果等待超过 `queue-ttl` 秒（默认 180），客户端会收到带说明的 504 响应。等待同一个模型的请求数量由 `queue-depth` 决定（默认 16）。队列状态由 `GET /v0/metrics` 中的指标 `llmhost_queue_depth`、`llmhost_queue_wait_ms` 和 `llmhost_queue_timeouts_total` 反映。
- **守护进程重启后模型会恢复。** 曾在显存中的模型列表保存在 `state.json` 中。

键：`queue-ttl`（值为 0 表示禁止等待：占用时立即拒绝并附说明）和 `queue-depth`。两者均无需重启即生效。

---

## 多 GPU 配置

守护进程通过 NVML（NVIDIA 管理库）识别所有显卡，并自动布局模型。

模型的主卡指定为能够完整容纳它的最快的显卡。显卡按计算能力排序：先比较 compute capability，相同时再比较显存容量。模型无法完整容纳的卡被排除在考虑之外。

如果加载时所选卡的空闲显存不足，则使用下一张容量足够的卡。手动设置的 `main-gpu` 和 `tensor-split` 优先于此选择。

任何一张卡都容纳不下的模型会立即分布到所有卡上。超过**所有显卡显存总量**的稠密模型（非 MoE）以混合模式运行：各层按显存比例分布到各卡，未能容纳的部分保留在内存中。MoE 模型则把专家移入内存。如果按计算重型模型的空间不够，空闲模型会被自动卸载。

- 可容纳性针对为模型选定的卡进行评估。每张卡的显存由 `lhctl status` 和 `GET /v0/status`（`gpus` 数组）显示；`lhctl models` 会指明每个模型所在的卡，值 −1 表示分布到所有卡。
- 与卡的绑定通过 `llmhost.conf` 中模型节的键 `main-gpu` 设置。这是偏好而非命令：如果模型在指定卡上无法完整容纳，而在另一张卡上可以，守护进程会把模型迁移过去，并在日志中记录一条俄语消息：「пин карты N не вмещает модель целиком — целиком на карту M」（含义：卡 N 的绑定容纳不下整个模型——整个模型放到卡 M）。
- `tensor-split` 显式设定各卡的份额，并严格按设定执行。同一个键也用于在容量较小的卡上设置部分层驻留内存，例如 `main-gpu = 0` 和 `tensor-split = 1,0`。当生成速度受处理器限制时，投机解码带来的收益最大（见“按模型覆盖参数”一节）。
- 两个模型可以绑定到同一张卡。只有两者都能容纳时才能同时运行；否则第一个留在显存中，第二个获得 `failed` 标记。此时不会自动卸载第一个模型。
- 引擎以变量 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 启动。没有它，CUDA 会按速度为显卡编号，按编号的绑定可能落在另一张卡上。

在配备两块显卡的测试配置中（3060 12 GiB 与 RTX PRO 4000 Blackwell 24 GiB，测量日期 2026-10-02），Qwen3.8-27B Q4_K_XL 在切分模式下为 23 token/s，配原生 MTP 模块为 36 token/s。MoE 30B-A3B 专家置于内存时为 26 token/s。目录按所有卡的总容量评估可容纳性。

---

## 添加与删除模型

模型目录就是磁盘上的一个普通文件夹（`models-dir`）；llmhost 自行跟踪其内容。

- **把 `.gguf` 文件放入目录**（手动下载或从其他计算机复制）：几秒内模型即出现在注册表和 API 列表中。无需重启，已加载的模型不受影响。llama.cpp 形如 `…-00001-of-00004.gguf` 的文件组是一个模型，而不是每个分片一条记录。
- **手动删除文件**——模型同样会从注册表中消失。
- **`lhctl rm`**（或全屏界面中的 `Ctrl-D`）删除模型及其全部相关文件：视觉投影、MTP 模块以及组内全部分片。没有回收站：删除立即执行且不可恢复。命令会请求确认；标志 `--yes` 可将其关闭。已加载的模型在删除前会自动卸载。

---

## 引擎：llama.cpp 与 anorthite

主文本引擎是 llama.cpp：守护进程为每个模型运行独立进程，规划显卡布局并
调整加载形态。第二个文本引擎 anorthite 自行把模型分布到各显卡上，守护进程
则管理哪些模型已加载、它们如何共享显存。

anorthite——basalt 的深度分支，在旧显卡支持上超越原项目：Ampere（RTX 30 系）及更新、包括 Ada（RTX 40 系）的显卡均可作为主卡或第二张卡工作，混合显卡对的放置方案也已改进；更老的世代应使用 llama.cpp 引擎。按需安装——用 `lhctl engine install anorthite`，或在首次运行时选择。
资产是基于该项目官方发行版的 llmhost 构建：为 Ampere 显卡（RTX 30 系列）
添加了双卡协同模式的支持，并修正了不同显卡组合的放置计划。安装需要
`uv`（Python 环境管理器）与 CUDA 13 的 cuBLAS 库。
各代显卡的支持以验收测量为依据（2026 年 12 月；同一参考请求，每个配置
跑两次；速度为提示处理后的平均生成速率）：

| 配置 | 模型 | 速度，令牌/秒 |
|---|---|---|
| RTX PRO 4000 Blackwell，模型整体在显存中 | Gemma-4-12B（13.4 GiB 包） | 47.7 |
| RTX PRO 4000 Blackwell，全部权重在内存中 | Gemma-4-12B（13.4 GiB 包） | 47.7 |
| RTX 3060，部分权重在内存中 | Gemma-4-12B（13.4 GiB 包） | 0.7 |
| RTX 4070，部分权重在内存中 | Gemma-4-12B（13.4 GiB 包） | 4.6 |
| RTX PRO 4000 Blackwell 为主卡，RTX 3060 为副卡，MoE 包 | Qwen4-35B-A3B NVFP4（32 GiB） | 177.4 |
| RTX 3060 为主卡，RTX PRO 4000 Blackwell 为副卡，MoE 包 | Qwen4-35B-A3B NVFP4（32 GiB） | 43.8 |
| RTX 4070，MoE 专家在内存中 | Qwen4-35B-A3B MXFP8（57.6 GiB） | 54.8 / 98.3 |

测量说明了什么。在快速机器上，把权重移入内存毫无代价：完全卸载与模型
驻留显存的速度相同——显存边界不必当作设计上的限制。在异构显卡对中，
顺序起决定作用：同一对卡会给出 177.4 与 43.8 令牌/秒两种结果，取决于
哪张是主卡；主卡应当是更快的那张，副卡持有冷权重。RTX 3060 +
RTX PRO 4000 Blackwell 的显卡对在 MoE 包上把专家完整放入两张卡的显存，
无需内存副本。RTX 3060 卸载时的速度由具体机器的总线决定（测量在接于
芯片组之后的显卡上完成；直接连到 CPU 线路的显卡上，数字会不同）。
Ada 显卡（RTX 40 系列）已在 RTX 4070 上通过验收（另一台机器，
PCIe 4.0 总线）：引擎加载并服务两个包，回答连贯。在 12 GiB 的显卡上，
总有一部分权重驻留内存，其速度与 RTX 3060 一样取决于总线：
Gemma-4-12B 给出 4.6 令牌/秒。MoE 包的两个数字分别对应两次运行：
专家缓存冷启动时 54.8 令牌/秒，预热后 98.3 令牌/秒——速度随工作
逐步上升，投机解码同时保持活跃。

basalt 的模型是 `.basalt` 包：单个文件，除权重外还包含投机解码草稿与
图像模块（如有所需）。官方目录有十一个仓库；包可从全屏界面目录
（F7 键）下载，或用命令 `lhctl pull anorthite:jesdga/Qwen4-35B-A3B-Basalt`。
在下载任何内容之前就能看出包是否装得下：目录中每个变体都带有探测结论
（整体装下 / 专家部分放入内存后装下 / 装不下），命令
`lhctl probe anorthite <模型> [--context N]` 则在不加载的情况下打印完整的
放置计划。

basalt 模型以 `b-<包名>` 标识，通过与 llama.cpp 模型相同的路由提供服务：
OpenAI 兼容 API 聊天、列表 `/v1/models` 与 `/v0/models`、加载 `/v0/load`。
前缀 `b-` 将包与 gguf 模型区分开。当包中带有图像模块时，模型可以理解
图像：通过 `vision` 设置启用——卡片中的 V 键或设置面板 `S`；没有该模块的
包不显示此设置。

空闲行为与 llama.cpp 不同。空闲 `anorthite-idle-min` 分钟后（默认十五分钟）
模型释放显存，但进程与对话仍在：第一个请求会继续对话，无需重新处理
历史记录；将模型恢复到工作状态约需半分钟。完全停止是独立的阶段
`anorthite-idle-stop-min`（默认关闭）。可用命令 `lhctl wake anorthite` 提前
将模型恢复工作——通常第一个请求会自动完成。守护进程重启后会恢复已加载
的 basalt 模型。

basalt 模型会向邻居让出显存。设置 `vram-elastic = on` 启用分段专家缓存：
当守护进程在同一显卡上加载 llama.cpp 模型时，它先把该缓存压缩到设定的
预留量，再将 basalt 模型转入空闲模式，只有在万不得已时才停止它。预留量
由命令 `lhctl vram anorthite 2048`（保持 2048 MiB 空闲）设置，由
`lhctl vram anorthite auto` 取消。

单个包的设置写入以其名称命名的 `llmhost.conf` 分节（例如 `kv`——KV 缓存
类别，`spec`——投机草稿数量），或在卡片设置面板（S 键）中编辑；设置的
完整列表见 [docs/API.md](docs/API.md)，路由 `/v0/models/family-setting`。
无需改动守护进程代码即可接入新引擎的契约也在此处、`/v0/engine/anorthite`
路由旁描述；实操细节见 [docs/CLI-linux.md](docs/CLI-linux.md) 的
「anorthite」一节。

## 图像：画师目录

![「图像」屏：画师及其大小与生成配方；I 键安装或更新引擎](tui-images-0.7.0.png)

图像由第二个引擎 sd-server 生成，它有自己的模型目录：`diffusion_models/`、`text_encoders/`、`vae/`、配方 `recipes/*.json` 和绑定文件 `llmhost-image.json`。它不包含在发行包中——应用会自行安装。命令 **`lhctl engine install sd`** 下载预构建归档（可执行文件、配方集与原始项目的许可证），校验其 SHA256 校验和，解压到与 llama.cpp 引擎并列的 `engine/sd/`，并记住已安装的版本。在引擎安装之前，生成图像或下载画师的尝试都会以一条易懂的消息结束，其中给出安装命令；在全屏界面中，图像屏上的 `I` 键启动同样的安装。预构建归档为 CUDA 构建（Ampere 及更新的显卡，经 PTX），且仅有 Linux 版本；更新即再次运行同一条命令，安装期间需要先卸载已加载的画师。画师的下载使用与语言模型下载相同的机制：

- **`lhctl image pull <名字>`**——从内置目录下载画师（不带名称——显示列表）。目录条目指向现有 Hugging Face 仓库中的具体文件：量化后的 diffusion 模型与编码器取自 unsloth，VAE 取自 Comfy-Org 的仓库。SHA256 校验和会经过校验，中断的下载会继续。文件按文件夹归位，绑定与配方自动写入——模型立即出现在 `lhctl image` 和 `/v1/images/models` 列表中。
- **自定义来源**——文件按约定文件夹摆放的 `org/repo` 仓库：恰好一个 `recipes/*.json`（sd-server 格式），以及 `diffusion_models/`（`.gguf`）、`text_encoders/`（`.gguf`）和 `vae/` 中各一个文件。
- **`lhctl image rm <名字>`**——从磁盘删除画师：其全部组件的文件、不再被任何人需要的配方，以及绑定记录。已加载的模型由守护进程自行停止。会请求确认；`--yes` 可将其关闭。

基于参考图的编辑（`/v1/images/edits`）只对配方在 `features` 字段中列出了 `ref_images` 功能的模型可用。引擎自身也读取同一字段：其中没有的，即视为不支持。对不具备该功能的模型的请求会得到带说明的 `400` 响应，而且引擎此时根本不会启动。还有第二个条件：如果模型配方声明了槽位 `llm_vision`（视觉投影器，当文本编码器是独立 GGUF 文件时引擎必需，如 qwen-image-2.1），则该投影器必须已下载。`lhctl image pull <名字>` 会下载它并补写入绑定；在此之前，编辑请求同样会得到带说明的 `400` 响应而不启动引擎。模型的编辑就绪状态在 `lhctl image` 中可见（“编辑”标记）。

在模型列表（`GET /v1/models`）中，画师以带 `img-` 前缀的标识符以及字段 `owned_by: llmhost`、`kind: image` 显示——客户端据此把它们与语言模型区分开。请求的 `model` 字段既可以写 `img-<id>`，也可以直接写 `<id>`：前缀是可选的。如果该字段为空而键 `image-model` 已设置，会自动加载其中指定的画师。画师运行在自己的显卡上（`image-gpu`；对单个画师，可以在其 `<id>` 节中用键 `main-gpu` 指定卡），并按通用规则与语言模型共享显存：正在生成的内容永远不会被卸载。

---

## 按模型覆盖参数

自动选取在大多数情况下给出最优结果。如果需要个别数值，可在同一个 `llmhost.conf` 中为模型创建一节。节标题是不带 `.gguf` 的文件名。修改在几秒内生效，无需重启：

```ini
[Qwen3.8-27B-UD-Q4_K_XL]
main-gpu = 1
cache-type = q8_0
ctx-size = 65536
system = 你是值班助手。回答要简短。
```

注释是以 `#` 或 `;` 开头的整行。旧的 `model_overrides.json` 只在 `llmhost.conf` 不存在时才会被读取。

| 键 | 含义 |
|------|-------|
| `ctx-size` | 模型上下文的大小（在 `parallel` 个并发请求之间平均分配） |
| `n-gpu-layers` | 在 GPU 上放置多少层（0——按调度器的计算） |
| `main-gpu` | 用于放置的卡号（0、1、……）；−1 或留空——自动选择 |
| `tensor-split` | 分布时各卡的份额；例如 `0,1`——全部放到卡 1 |
| `cache-type` | KV 缓存：`f16` / `q8_0` / `q4_0`。不设置时由规划器选择类别：当未压缩的 f16 缓存达不到模型的训练上下文上限时使用 q8_0。手动设置的值优先于高精度模式和各类布局（密集层拆分与专家部分放置都按它计算缓存）；命令 `lhctl cache-type` |
| `mtp-mode` | 该模型的投机解码：`on` 和 `off` 明确地开启和关闭它——不受草稿接收控制器与 MTP 模块有无的影响；`auto`——由 `[general]` 中的公共键 `mtp-mode` 决定（覆盖随之清除） |
| `system` | 用于未携带系统提示的请求的系统提示 |
| `model-draft` | 投机解码的草稿模型（标识符、名称或路径） |
| `spec-type` | 投机解码的类型：`draft-simple`（默认）、`draft-mtp`、`eagle3`、`ngram-*` |
| `draft-n-max` | 该模型的草稿深度——引擎在一个生成步骤中提出的草稿数量（`0`–`64`）。手动设置的值原样传给引擎，并对该模型关闭自动选取；未设置——适用自动选取（见「草稿深度的自动选取」）。命令 `lhctl draft-n-max`，卡片中的 N 键 |
| `draft-card` | `spare`——把文件式草稿模型 `draft-simple` 放到备用卡上。目的是腾出主模型的显存；草稿模型在较弱的卡上速度通常较低。不适用于 MTP 草稿：它必须位于主模型所在的卡上（两者共享 KV 缓存的计算图），移动会破坏加载 |
| `expert-card` | `spare`——当专家完全移到处理器上时（`exps=CPU`），把 MoE 的部分专家块放到备用卡；对部分放置（`n-cpu-moe`）不生效 |
| `moe-cache-mib` | **该**模型的 MoE 热门专家缓存大小。三个值——三种决定：`N`——为该模型设置以 MiB 计的大小；`0`——对该模型禁用缓存（调度器静态放置专家）；`-1`——回到 `[general]` 中的公共键 `moe-cache-mib`（那里 `0` 为关闭、`N` 为对所有模型、`-1` 为自动选取），即从节中删除该键。显式禁用与没有自己的决定是两回事：不同模型有不同的最优值，长上下文中缓存可能不划算，而较小、常被使用的专家集合则相反 |
| `thinking-mode` | 该模型的思考模式：`auto`——引擎按请求模板判断，`on`/`off`——强制开启或关闭（标志 `--reasoning`）；命令 `lhctl thinking`，卡片中的 T 键 |
| `vision-mode` | 该模型的图像处理：`auto`——当 mmproj 视觉投影的名称与模型名称对应时启用投影，`off`——模型不带投影运行；命令 `lhctl vision`，V 键 |
| `precision-first` | 该模型的高精度模式：`on`——KV 缓存强制使用 f16（用户显式的 `cache-type` 优先），思考模式开启，上下文溢出返回带说明的错误 400 而不是悄悄改写历史，驻留时间加倍；`off`——常规模式。命令 `lhctl precision`，P 键；与 `thinking-mode` 的关联见“核心功能”一节 |
| `ubatch` | 该模型的物理包（ubatch）大小：`128`–`16384`；未设置——适用 `[general]` 中的公共键 `ubatch`。计算缓冲区随包大小伸缩，对于长上下文的混合架构模型这一点很显著：在约一百万 token 的上下文上，把包从 2048 降到 512 可释放约 15 GiB 显存（在稀疏注意力模型上实测），24 GiB 显卡上的一百万上下文正是在 512 这一值下装得下的。该值同时送达规划器：内存计划按模型实际运行所用的同一个包计算。高于 2048 的值会一并提高引擎的逻辑包；否则引擎会把物理包限制为逻辑包（2048）。若此处与 `[general]` 均未设置，引擎按 512 的包运行，而规划器按 2048 预留缓冲区，因此长上下文需要显式设置该值 |

**投机解码。** 对内置 MTP 的模型（Qwen3.6/3.5、GLM-4.5 及同类），加速无需任何键即可开启：从 GGUF 文件读取特征 `nextn_predict_layers`，投机解码以 `draft-mtp` 模式工作。

如果模型的 Hugging Face 仓库中有原生 MTP 模块（子文件夹 `MTP/`），`lhctl pull` 会随模型一起下载与量化相配的文件，加载时它自行接入。如果模块没有足够的空间，加载会在不带投机解码的情况下重试。关闭开关是 `[general]` 中的 `mtp-mode = off`。不兼容的一对不会加载，并说明原因。

**草稿深度的自动选取。** 带 MTP 草稿的模型在加载时会收到引擎键 `--spec-draft-n-max` 的值——一个生成步骤中提出多少个草稿。引擎的默认值是 3，而这远非最优：在 2026-12-05 的测量中（引擎 b12974，24 GiB 显卡），模型 gemma-4-12b 在深度 3 时为 124 token/s，在深度 24 时为 374 token/s（×3.0）；模型 Qwen3.8-27B 在深度 3 时为 94 token/s，在深度 12 时为 174 token/s（×1.9）。该值会自动选取：模型以 `[general] draft-n-max` 的起始深度 12 运行，该深度的指标取自运行中模型的计数器（每个解码步骤的 token 数与每步耗时），其余深度在空闲窗口中逐个尝试。决定依据的是每毫秒步骤的 token 数，而不是草稿接收比例——该比例在小深度上总是更高。找到的深度保存在模型档案中，在后续加载时生效并能在守护进程重启后保留；更换引擎版本会让选取重新开始。手动值通过命令 `lhctl draft-n-max <模型> auto|0…64` 或全屏界面卡片中的 N 键设置，并对该模型关闭选取；`[general]` 中的键 `draft-n-max` 取值 `0` 则对所有模型关闭它。

草稿模型可以是 MTP 模块、同一家族的较小模型，或手动指定的模型。草稿模型始终**完整**放置在显卡上，包括输出层，并且与主模型有多少层放进了 GPU 无关。

在部分放置模型时这一点尤为重要。测量日期 2026-10-06：27B 模型在 12 GiB 卡上（65 层中 24 层在 GPU，生成受处理器限制）不带投机解码为 3.6 token/s，带 MTP 模块为 8.3 token/s（×2.3）。MoE 30B 专家置于内存、手动搭配 `model-draft = Qwen3-0.6B-Q8_0` 时，速度从 29.8 提升到 37.2 token/s（×1.25）。如果没有原生 MTP，可以使用同一家族、共享分词器的草稿模型，通过键 `model-draft` 和 `spec-type = draft-simple` 指定。

**草稿接收控制器。** 草稿 token 的接收比例随请求而变化——即使在同一个模型上，它也在 0.64 到 0.98 之间。在失败的请求上，投机解码可能比普通生成更慢。

守护进程从引擎进程的日志读取统计；观察窗口按 accepted 和 generated 计数器计算。如果接收比例连续三个窗口稳定低于 `draft-accept-floor`，且每个窗口累计的草稿 token 不少于 `draft-accept-min-tokens` 个，自动草稿模型会被关闭，模型在不带投机解码的情况下重启——直到守护进程的下一次重启为止。该决定只在空闲时、且显存中只有一个模型时作出。手动设置的 `model-draft` 不会被关闭——日志中会写入警告。

例外是 Qwen3.8-Flash-Next：在真实文本上，它的原生 MTP 模块在全部五个受检的模型转换变体中都稳定给出 0.32–0.41 的接收比例（量化与模块来源对此没有影响）。控制器会自行关闭这样的草稿模型，不带投机解码时模型运行得更快。

---

## 调度器的自适应与显存余量

按公式计算可容纳性只能得到近似值：由于 MoE 的工作缓冲区、混合架构和 NVFP4 格式，误差可达一个 GiB。因此守护进程**会根据实际加载修正计算**。

每次成功加载后，守护进程通过 NVML 测量模型实际占用了多少显存，并把实际值与权重加 KV 缓存之和的差写入 `model_profiles.json`。每种启动形态单独有一条记录：输出层在卡上还是在内存、缓存类型、ubatch 大小、引擎类别、专家是否移入内存、分布了多少层。记录会按另一个上下文大小换算，下一次加载即按它规划。

如果计算判定输出层在卡上放不下，守护进程仍会尝试带着输出层加载模型。当内存确实不够时，模型会在输出层不在卡上的情况下重启，这次失败会被记住。日志中与这些事件对应的是 `profiles:` 行。配置档案文件可以删除——之后调度器会重新开始积累。

在尚未测量的形态上，内存开销可以由**计划校正器**给出——一个在本机“预测/实际”对上训练的线性模型。策略由 `[general]` 中的键 `planner` 设置，无需重启即生效：`heuristic`——仅解析计算，同时对继续积累（默认值）；`hybrid`——校正器对每个未测量的计划给出答案；`auto`——守护进程自行管理校正器的循环：积累对，在对足够多时（当前引擎版本不少于 30 次加载、不少于 8 种不同形态）训练模型，在留出的加载上检验并启用，当新鲜加载上的精度退化时将其关闭，直到引擎版本更换。

校正器的预测只在可信范围内应用：距解析计算不超过 ±3 GiB，且在 64 MiB…8 GiB 的带内；已测量的配置档案优先于校正器。无论键取何值，“预测/实际”对都写入 `planner_pairs.json`，校正器模型写入 `planner.model`，循环阶段写入 `planner_auto.json`；策略与阶段在 `/v0/status`（`planner` 块）中可见。

规划时，守护进程总是在卡上保留 **1.5 GiB 的余量**。llama.cpp 自身的可容纳性检查此时被标志 `-fit off` 关闭，余量取代它。余量覆盖相邻卡上 CUDA 上下文的初始化（库会初始化每张可见的卡，在几乎占满的卡上这会使启动不可靠），以及图像处理时的消耗峰值。计算计入卡上的全部负载：视觉投影与草稿模型连同权重一起放置在卡上。

MoE 专家的体量是精确读取的：从 GGUF 张量列表汇总名称中含“exps”的张量，而不是取文件的百分比。“内存是否足够”的检查与模型留在卡上部分的预算都取决于这一总和。

部分放置专家时，列表按块读取：部分家族的前几块不含专家，“每层平均分”会高估需要移动的体量。移动通过引擎的标准标志 `--n-cpu-moe` 执行。

“专家在内存中”形态、专家的部分放置以及稠密模型的部分分布同样会被建立档案。它们占用的内存由两部分组成：显存部分取自测量，内存部分取自预先已知的文件大小。

---

## 自动选取参数

该功能默认开启（`auto-params = true`）。在启动每个模型之前，llmhost 执行以下操作。

- 把**上下文**选为对该模型和您的显卡而言可能的最大值，而不是固定的最小值：现代模型这是数万 token。SWA 窗口从 GGUF 元数据读取：gemma-4 的局部层不会削减全局层的上下文。
- 把 KV 缓存**压缩**到 `q8_0`，但仅当未压缩的缓存无法容纳合理的上下文时。在小模型上，压缩会在没有收益的情况下使速度降低几个百分点。如果上下文已手动设置（`ctx-size`）且未压缩的缓存能够容纳，则不开启压缩：f16 下解码更快、质量更高。
- 对**内存受限的 MoE 模型**，先检查专家的部分放置：前几个块移入内存，其余留在卡上。留在卡上的每个块都在每个 token 上省去一次与内存的交换。如果该方案容纳不下或内存不足，专家整体移入内存。
- **考虑模型从哪里读取。** 来自本地磁盘的文件按需惰性读取。如果模型位于网络磁盘上，llmhost 会在启动后一次性把文件顺序读入页缓存：否则生成的最初几分钟会因冷页面而中断。

每个选择都可在 `/v0/status`（`auto` 块）和日志中看到。如果不需要自动化，请设置 `auto-params = false`：计划将在没有自动步骤（KV 压缩、专家在内存中、预热）的情况下构建，GPU 上的层数取自 `ngl`。`[general]` 中 `ctx` 的值是**计划的下限**，而不是精确指定：调度器不会把上下文降到该值以下，但也不会削减能容纳到自己最大值的模型（实际上，`auto-params = false` 时 `ctx = 8192` 对 qwen3-0.6B 给出的仍是同样的 40960）。可以为单个模型精确设置上下文：命令 `lhctl ctx <模型> <n>`（其节中的键 `ctx-size`）。该值设定调度器的预算，并像同一个下限那样工作；不能用它从上方限制模型。

NVIDIA 卡上的显存数据取自 NVML；空闲 VRAM 在遥测误差范围内与 `nvidia-smi` 一致。

---

## 接入客户端应用

支持 OpenAI API 的应用需要三个参数。

> **完整的 API 契约**——端口、密钥、端点、错误形式与兼容性保证——见 [API.md](API.md)。在运行中的服务器上快速验证契约：`python3 tests/api_e2e.py --quick`。与 Ollama 的对比——见 [vs-ollama.md](vs-ollama.md)。复现测量使用脚本 `bench_vs_ollama_linux.py`。

- **地址（base URL）：** `http://127.0.0.1:7330/v1`
- **API 密钥：** 数据目录中 `token.txt` 的内容。`GET http://127.0.0.1:7331/v0/credentials` 显示同一个密钥。
- **模型名称：** `GET /v1/models` 中的具体名称，例如 `Qwen3-0.6B-Q8_0`。不指定时，由最后加载的模型应答。

从命令行验证：

```bash
TOKEN=$(cat ~/.local/share/llmhost/token.txt)
curl http://127.0.0.1:7330/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"model":"any","messages":[{"role":"user","content":"你好！"}]}'
```

通过 `lhctl` 执行同样的操作——令牌与端口自动确定：

```bash
lhctl status
lhctl models --raw
lhctl load Qwen3-0.6B-Q8_0
```

脚本可以使用端口 `7331` 上的 Control API，密钥相同。状态——`/v0/status`，模型列表——`/v0/models`，加载与卸载——`/v0/load` 和 `/v0/unload`，目录与下载——`/v0/catalog/search`、`/v0/catalog/model`、`/v0/pull`（启动、状态与停止——`DELETE`），引擎测量——`/v0/bench`，密钥——`/v0/credentials`，指标——`/v0/metrics`，退出——`/v0/quit`。

Hugging Face 私有仓库：在启动守护进程之前，把您的令牌放入变量 `HF_TOKEN`。

**安全性。** 默认情况下，两个 API 都监听 `127.0.0.1` 并要求 Bearer 密钥。文件 `token.txt` 自动创建，权限为 0600，密钥为加密随机。浏览器客户端的 CORS 只对来自 `localhost` 和 `127.0.0.1` 的请求开放。外部前端加入 `cors-origins`。

**局域网中的服务：** `[general]` 中设置 `openai-bind = 0.0.0.0` 和 `openai-port = 5050`。OpenAI 端口监听所有接口。此时 Bearer 密钥被强制启用：不存在没有密钥的开放 API。Control API 始终保持在 localhost。

---

## 设置：llmhost.conf

唯一的配置文件是数据目录中的 `llmhost.conf`，格式为 INI。`[general]` 节是通用设置，其余节是按模型的覆盖（上文已述）。文件可以手动编辑、通过 `lhctl set` 或通过 API（`GET` 和 `POST /v0/settings`）编辑。命令 `lhctl ctx`、`lhctl engine use` 和 `lhctl engine update` 也把自己的值写入这里。

大多数键**无需重启**即生效：守护进程监视该文件，并在几秒内以新值平滑重启引擎进程。端口、`openai-bind`、`openai-auth` 和 `cors-origins` 只在 `systemctl --user restart llmhostd` 之后生效。

```ini
[general]
models-dir = /data/models
ctx = 4096
```

`[general]` 的主要键。完整表格见 `lhctl set` 与 [CLI-linux.md](CLI-linux.md) 第 6 节。

| 键 | 默认 | 含义 |
|------|-----------|-------|
| `openai-port` | 7330 | OpenAI 代理端口（需重启） |
| `control-port` | 7331 | Control API 与 lhctl 的端口（需重启） |
| `openai-bind` | 127.0.0.1 | `"0.0.0.0"`——可从局域网访问；此时 Bearer 密钥为必填（需重启） |
| `openai-auth` | true | 在端口 7330 上要求 Bearer 密钥（需重启） |
| `cors-origins` | — | 以逗号分隔的 CORS 受信来源（Origin）（需重启） |
| `queue-ttl` | 180 | 在队列中等待多少秒；0——不等待 |
| `queue-depth` | 16 | 等待同一个模型的请求数上限 |
| `models-max` | 2 | 在显存中保留多少个模型（0——无上限；多余的会被卸载——先卸载最久未被访问的） |
| `parallel` | 1 | 每个模型的并发请求数（上下文在它们之间平均分配） |
| `auto-params` | true | 自动选取：尽可能大的上下文、KV q8_0、按卡分布 |
| `ctx` / `ngl` | 4096 / 999 | 手动设置的上下文与 GPU 上的层数（`auto-params = false` 时） |
| `ubatch` | 0 | llama-server 的物理包（ubatch）大小；0——引擎默认值 |
| `unload-after-min` | 15 | 卸载前的空闲分钟数；0——永不 |
| `gpu-pin` | true | 把模型放置到能完整容纳它的最快的卡上；若那里空闲显存不足——放到下一张 |
| `auto-draft` / `mtp-mode` | true / auto | 投机解码：同一家族的较小模型或 MTP 模块（`auto\|on\|off`） |
| `draft-accept-floor` | 0.5 | 如果草稿 token 接收比例连续三个窗口低于该阈值，自动草稿模型会被关闭，模型不带它重启；0——关闭控制器 |
| `draft-accept-min-tokens` | 1000 | 草稿 token 少于该数量的窗口不计入控制器 |
| `draft-n-max` | 12 | MTP 草稿的起始深度，直到自动选取收集到自己的测量数据（见「草稿深度的自动选取」）：引擎默认一个步骤提出 3 个草稿，在已测量的模型上找到的深度带来 ×1.9–3.0 的提升。自动选取找到的深度优先于此键；`0`——不向引擎传递该标志并关闭选取。模型节中的手动值优先于一切 |
| `models-dir` | `<data>/models` | GGUF 模型目录 |
| `engine-build` | — | 引擎构建（`cuda12`、`cuda13` 或 `vulkan`）；空——按硬件选择 |
| `engine-release` | — | 引擎的固定版本（随附清单中为 `b13411`）；由命令 `lhctl engine update` 写入 |
| `llama-server` | — | llama-server 的路径；空——使用已安装的引擎 |
| `moe-cache-mib` | 0 | 显存中 MoE 热门专家缓存的大小：`0`——关闭，`N`——以 MiB 计的大小，`-1`——调度器自行选取。该大小计入计划：紧张的模型分得较少，不会出现内存溢出 |
| `planner` | heuristic | 计划校正器的策略——在未测量的形态上细化内存开销（详见“调度器的自适应与显存余量”）：`heuristic`——解析计算，“预测/实际”对继续积累；`hybrid`——校正器对每个此类计划给出答案；`auto`——守护进程在对足够多时自行启用校正器，精度退化时将其关闭；无需重启即生效 |
| `quality-verifier` | — | 验证器模型：它完成与被检模型相同的检验任务，其回答必须与被检模型的回答一致；不一致是推理错误的标志。空——质量被视为“未测量” |
| `extra-args` | — | 每个 llama-server 进程的附加标志，以空格分隔、一字不差地照记（用于实验构建与稳定版中还没有的标志）；标志的含义由接收它们的引擎决定 |
| `lang` | auto | 界面语言：`auto`——按机器的区域设置（俄语环境→俄语，任何其他环境→英语），`ru`/`en`——强制；无需重启即生效（`lhctl` 界面与守护进程对客户端的应答） |
| `image-gpu` | 0 | 图像引擎的卡；对单个画师可以在其 `<id>` 节中用键 `main-gpu` 设置自己的卡——它优先于公共值 |
| `image-model` | — | 在不带 `model` 字段的 `/v1/images/*` 请求到达时自动加载的画师；空——仅手动加载 |
| `image-idle-min` | 15 | 图像引擎停止前的空闲分钟数；0——永不 |
| `image-models-dir` / `image-engine` / `image-extra-args` | — | 图像模型目录 / sd-server 路径（空——`engine/sd/`）/ sd-server 的附加标志，一字不差地照记 |

### 从实验性引擎回退

如果模型运行在第三方的引擎构建上（键 `llama-server` 指向它，`extra-args` 设置它的标志），而出了问题，回到标准发行版只需几秒，且无需重新安装：

```ini
[general]
llama-server =
moe-cache-mib = 0
extra-args =
```

守护进程会无需重启地应用这些键，对模型的下一个请求会把它加载到已安装发行版的引擎上。第三方构建位于单独的目录中，不妨碍 `lhctl engine update`；当标准引擎更新并获得所需能力之后，第三方构建与附加标志可以直接删除。

工作状态（`last_model`、`mtp_choices`）单独保存在 `state.json` 中，而不是配置里。旧 `config.json` 中的设置在新守护进程首次启动时自动迁移。

---

## 面向 Prometheus 的指标

Control API 上的 `GET /v0/metrics`（使用同一个 Bearer 密钥）返回 Prometheus 格式的文本：按模型的请求、流量与错误，来自响应的 token 数，各种时长，以 token/s 计的平滑速度，各卡的显存占用与模型的当前状态。

抓取器在 `prometheus.yml` 中配置，使用 `bearer_token`。对局域网内的客户端而言，这是主要的观测点，取代在 `log.txt` 中翻找。

---

## 故障排查

- **日志。** `journalctl --user -u llmhostd -f` 和数据目录中的 `log.txt`（轮转上限 1 MiB）。报告问题时首先需要这些信息：版本、参数选择、拒绝原因、卸载记录与 `orphan:` 行。
- **“端口被占用”。** 端口 7330 或 7331 已被其他进程占用。请在 `llmhost.conf` 中修改端口，并执行 `systemctl --user restart llmhostd`。
- **模型“放不下”。** 请在目录中选择更轻的量化——变体按体量升序排列——或者更小的模型。每个变体都标明了所需显存。
- **“仓库未找到、为私有或需要令牌”。** 仓库是私有的。请在 huggingface.co 获取免费令牌并设置 `HF_TOKEN`。
- **“第二个守护进程无法启动”。** 守护进程已在运行：每个数据目录只允许一个实例，这由 pid 文件的锁控制。
- **应用更新后引擎“不对”。** 固定版本保存在 `engine-release` 中，在更新后依然保留。固定版本与实际安装版本的差异可在 `lhctl engine status` 中看到——字段 `installed_release` 和 `mismatch`。

---

## 文档

- [CLI-linux.md](CLI-linux.md)——实用参考手册：全屏模式、全部 lhctl 命令、Control API 的 curl 示例、配置、诊断。
- [API.md](API.md)——OpenAI 兼容 API 与 Control API 的完整契约。
- [vs-ollama.md](vs-ollama.md)——测量数据与 Ollama 的对比。
- [RELEASE_NOTES.txt](../RELEASE_NOTES.txt)——当前发行版的新变化。

---

## 许可证

自 0.7.0 起，项目以 **GNU Affero General Public License v3.0 only**（AGPL-3.0-only；完整文本见 [LICENSE](../LICENSE)）分发。允许自由使用、学习、修改与再分发——包括商业用途与法人使用；原则性要求只有一个：派生作品与组合作品仍以开源的 AGPL-3.0 分发，而且通过网络提供修改后的版本时，须向该网络的用户提供其源代码（许可证第 13 条）。“Only”表示许可证的未来版本不适用于本程序——只有第 3 版。权威文本是 LICENSE 中的英文原文；译文（包括俄语译文）都不是官方的。

项目的许可证沿革：到 v0.6.0-beta11（含）为止的发行版以双 GNU GPL 分发（v2——个人使用，v3——商业使用）；v0.6.0-beta12 至 v0.6.0-beta23 一线为专有许可证 v1.2（个人非商业使用与修改无需事先协调，其余须经权利人书面许可）。许可证条款不可撤回：已获得的副本仍按获得时的条款保留。对用户只有一点请求——不要把本软件用于危害：在任何适用司法辖区内违法的用法，都不在项目的精神之内。

引擎 llama.cpp 以 MIT 许可证分发（github.com/ggml-org/llama.cpp）。它不包含在发行包中：引擎单独安装（在安装应用时，或通过命令 `lhctl engine install`），并继续遵循自己的许可证。图像引擎 sd-server（stable-diffusion.cpp）同样采用 MIT 许可证：它单独安装（`lhctl engine install sd`），原始项目的许可证包含在其归档中。神经网络模型是第三方内容：其条款由其权利人确定，项目的许可证不适用于它们。
