# llmhost

[![Package in the ALT Linux Sisyphus repository](https://repology.org/badge/version-for-repo/altsisyphus/package:llmhost.svg)](https://packages.altlinux.org/en/sisyphus/srpms/llmhost/)

> Other languages: [Русский](../README.md) · [中文](README.zh.md) · [Português (BR)](README.pt-br.md)

llmhost is designed for running neural network models locally on your machine under Linux: large language models (LLMs) and image generation. Privacy and the ability to work in an air-gapped environment are ensured. It is a shell around the llama.cpp and anorthite engines for text models and around sd-server (based on stable-diffusion.cpp) for images; by applying optimized, automatically computed launch parameters, the application achieves the fullest possible utilization of system resources and a significant increase in generation speed.

The application consists of two parts. `llmhostd` is a background service (the daemon): it launches the models and watches the memory of the video cards. `lhctl` is a console interface with a full-screen text mode: through it you operate the application, manage its parameters and engines, and create API access tokens.

The models are computed by the engine — a separate program that llmhost starts and stops. For text models it is [llama.cpp](https://github.com/ggml-org/llama.cpp) in official builds, without any modifications, as well as the second engine, anorthite — a deep fork of basalt that surpasses the original project in older-card support; for images it is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), which the application installs itself with one command (`lhctl engine install sd`).

![lhctl 0.9.0-beta main screen: the model registry, the state of the cards and the artists, the key bar](tui-main-0.9.0-beta.png)

## Contents

- [Key Capabilities](#key-capabilities)
- [Installation](#installation)
  - [The package in the ALT Linux Sisyphus repository](#the-package-in-the-alt-linux-sisyphus-repository)
  - [A package for Debian and Ubuntu](#a-package-for-debian-and-ubuntu)
  - [The First Run from Scratch](#the-first-run-from-scratch)
- [Building from Source and the systemd Service](#building-from-source-and-the-systemd-service)
- [lhctl: Quick Reference](#lhctl-quick-reference)
- [Model Lifecycle: Load, Retention, Unload](#model-lifecycle-load-retention-unload)
- [Serving Multiple Models Concurrently](#serving-multiple-models-concurrently)
- [Daemon Orchestration (harness)](#daemon-orchestration-harness)
- [Multi-GPU Configurations](#multi-gpu-configurations)
- [Adding and Removing Models](#adding-and-removing-models)
- [Engines: llama.cpp and anorthite](#engines-llamacpp-and-anorthite)
- [Images: the Artists Catalog](#images-the-artists-catalog)
- [Overriding Parameters per Model](#overriding-parameters-per-model)
- [Planner Adaptation and VRAM Headroom](#planner-adaptation-and-vram-headroom)
- [Automatic Parameter Tuning](#automatic-parameter-tuning)
- [Connecting Client Applications](#connecting-client-applications)
- [Settings: llmhost.conf](#settings-llmhostconf)
  - [Rolling Back an Experimental Engine](#rolling-back-an-experimental-engine)
- [Metrics for Prometheus](#metrics-for-prometheus)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)
- [License](#license)

---

## Key Capabilities

- **A single interface for LLM access.** The client is configured against the BaseURL `http://127.0.0.1:7330/v1`. The access token — the API key — is created and managed in the `lhctl` full-screen interface. Whichever model you choose, the BaseURL and the token remain the same.
- **Several models at once.** Several models can reside in video memory (VRAM) at the same time — no more than two by default, for example a conversational model and a document-search model. Every request selects a model by name. If there was no room for a new model, the one that has not been addressed the longest is unloaded; its next request loads it again.
- **Multi-GPU configurations.** A model is placed on the fastest card on which it fits in full. If at the moment of loading that card has little free memory, the next card with enough room is taken. A model that fits no single card is distributed across all of them. For MoE models (mixture of experts — "a mix of experts"), experts are placed in system RAM when memory is short.
- **A Hugging Face catalog with guidance.** Models can be searched right from `lhctl` — with the `search` command or in the full-screen mode. Even before downloading, it is visible whether the model will fit on your cards and what context it will get, that is, how much text it can take into account in one request. For each model the catalog offers a quant — a variant with weights compressed to lower precision. Before a download starts, an estimate is printed — the final size line by line, before the first downloaded byte; if companions (an MTP module and a vision projection) are downloaded together with the model, the program asks whether they are needed, and the answer n downloads only the model file. An interrupted download resumes from where it stopped, and a running one can be stopped at any moment (`lhctl pull stop` or `Ctrl-X` in the interface): the partially downloaded file is kept and completed on a repeat. The integrity of the downloaded file is verified with the SHA256 algorithm.
- **The second text engine, anorthite.** It installs with one command (`lhctl engine install anorthite`) or at the first run. The models are `.basalt` packs from the built-in catalog: before anything is downloaded, a probe shows whether the pack fits your cards and with which context. A loaded pack answers through the same OpenAI-compatible routes as the llama.cpp models. When idle, the model releases video memory while keeping the conversations: the first request continues the dialogue. See the "Engines: llama.cpp and basalt" section for details.
- **Image generation.** The second engine, sd-server, is installed with one command (`lhctl engine install sd`). Models that paint from a text description — the program calls them artists — are downloaded from the built-in catalog (`lhctl image pull z-image-turbo`) or from any Hugging Face repository whose files are laid out in the accepted folders. All three components of a model (the diffusion model, the text encoder and the VAE) are placed into their categories automatically, and a component shared by several artists is downloaded once. Generation and editing by a reference image go through the OpenAI-compatible routes `/v1/images/generations` and `/v1/images/edits`. An artist works on its own card (`image-gpu`) and shares video memory with the language models without unloading busy ones. See the "Images: the Artists Catalog" section for details.
- **Automatic parameter tuning for your hardware.** Before a model is launched, llmhost itself chooses the context size, the degree of KV cache compression (the attention cache: it stores the results of processing the text already read and grows together with the context), and the placement of a large MoE model across the cards. As a rule, the automatic configuration yields optimal parameters. Manual configuration mode is enabled with the `auto-params = false` parameter — after that, the remaining parameters are set through `lhctl`.
- **Speculative decoding.** Speculation speeds up generation: an auxiliary model, the draft, proposes several tokens ahead at once, and the main model verifies them in a single pass. A native MTP module (multi-token prediction — "a prediction of several tokens") and the nextn layers built into a model (Qwen3.6, GLM) are attached without any configuration. Together with the chosen quant, `lhctl pull` downloads a matching MTP module and a vision projection (the mmproj module, which lets a language model understand images), if they are present in the repository; among several MTP variants, the one with the same quantization class as the main model is taken. Speculation is enabled and disabled in the model card with the `mtp-mode = off/on/auto` keys.
- **Thinking control.** The thinking mode — the model's deliberation before its final answer — is set separately for each model with the `lhctl thinking <model> auto|on|off` command or the T key in the full-screen interface card. The mode is passed to the engine as the `--reasoning` flag; with the value `auto`, the engine decides on its own from the request template.
- **The precision-first high-accuracy mode.** For agent work (programs that address the model for many steps in a row) the mode is enabled with one command, `lhctl precision <model> on` (the P key in the card or the `POST /v0/models/precision` request). In this mode the attention cache is kept in the full f16 format by force (an explicit user `cache-type` takes precedence), thinking is enabled, a context overflow returns a 400 error with an explanation instead of editing the conversation history without warning, and the model's retention time in video memory is doubled. The mode is linked with thinking symmetrically: enabling one enables the other with the same configuration entry, and turning thinking off turns the precision mode off as well.
- **Named state checkpoints.** A model's slot — the context of one conversation together with its computed cache — can be saved under a name and returned to at any moment: `POST/GET/DELETE /v0/models/checkpoint` or the `X-Llmhost-Restore: <name>` header in a request. Without the header, restoration happens automatically, by a match of the conversation's beginning (the hash of the message prefix). A snapshot is neither consumed nor removed on its own — only by an explicit request. Working with long documents stops paying the repeated prompt processing on every return to the conversation.
- **Self-tuning on real measurements.** The planner — the part of the daemon that computes the load parameters — learns from live traffic: measured speeds are written into the model's profile together with the actual context length, and in idle time the planner itself tries neighboring MoE cache sizes and stays with the best one. A variant that is faster but answers worse is not accepted: during the same idle time the model runs small verification tasks (finding a fact in a context, working with tools, code), and its answers are compared with the current ones; if a verifier model is designated, agreement with its answers is required as well. The tuning progress is visible in the model card and in `/v0/metrics` (`llmhost_loop_*`).
- **Video memory retention.** A model that nobody addresses is unloaded from video memory after 15 minutes of idle time; the retention time is set in the settings. The very first API request to the model loads it back.
- **Metrics.** `/v0/metrics` serves metrics in the Prometheus format: requests, errors, tokens, generation speed, card memory, and also the engine's own readings per model — the decode speed (token generation) and the prefill speed (prompt processing), the share of accepted drafts — taken from the running processes. `lhctl metrics -w` and the metrics screen of the full-screen interface (the `m` key) show them as a table and a chart.
- **A closed API.** The local API requires a personal access token — unlike many similar applications. A third-party program on the same computer will not be able to use the model without your knowledge. This is done so that the machine's resources are spent only under your control.

---

## Installation

**The transparent path (recommended).** The release archive is verified and
read before anything is launched, and the network is not used during the
installation. Three files are downloaded from the releases page (check there
that the version is the one you expect, or put a specific tag into the
addresses):

```bash
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/llmhost-0.9.0-beta-linux-x64.tar.gz
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/llmhost-0.9.0-beta-linux-x64.tar.gz.sha256
curl -LO https://github.com/bkisonka/llmhost/releases/latest/download/install.sh
sha256sum -c llmhost-0.9.0-beta-linux-x64.tar.gz.sha256
```

Then the archive is unpacked, the installer is read and run from the unpacked
directory — it finds the release files next to itself and downloads nothing
again:

```bash
tar -xzf llmhost-0.9.0-beta-linux-x64.tar.gz && cd llmhost-0.9.0-beta-linux-x64
less install.sh    # the installation does what the file header describes
sh install.sh
```

**Release signature.** The checksums of all release files are collected in a
single `SHA256SUMS` file signed with the developer's key (the minisign
tool); the project public key is published on the releases page.

The project public key (minisign):

```
untrusted comment: minisign public key C2BF158FB5BADF63
RWRj37q1jxW/wqMo9z+8YoVkJlGZB/W60VuCf+1olgrmBR4Ljt5b5faI
``` The files
`SHA256SUMS` and `SHA256SUMS.minisig` are downloaded together with the rest
and verified before the installation:

```bash
minisign -Vm SHA256SUMS -p llmhost.pub
sha256sum -c SHA256SUMS
```

**The quick path** — one command downloads and runs the installer at once:

```bash
curl -fsSL https://github.com/bkisonka/llmhost/releases/latest/download/install.sh | sh
```

Debian and Ubuntu have a package — the installation method is described in
the "A package for Debian and Ubuntu" subsection below; for ALT Linux there
is a package from the Sisyphus repository.

**A package for Debian and Ubuntu.** `sudo dpkg -i
llmhost_0.9.0-beta_amd64.deb` puts `llmhostd` and `lhctl` into
`/usr/lib/llmhost` and `/usr/bin` (a symbolic link); the session owner
registers the service with `/usr/share/llmhost/install-systemd.sh`. The
application data stays in the home directory.

The installer behaves the same on both paths: it asks for the directory for
models, suggesting the default path, and writes the answer into the
`llmhost.conf` configuration file; the directory can be set without the
question, with the `--models-dir PATH` flag. It then verifies the integrity
of the archive, installs `llmhostd`, `lhctl` and the engine manifests into
`~/.local/lib/llmhost`, creates the `lhctl` symbolic link in
`~/.local/bin` (this directory is part of `PATH`) and registers and starts
the systemd service. **Root is not needed and sudo is not used**: everything
stays in the home directory, the service is registered as a systemd **user**
unit, and the data is stored in `~/.local/share/llmhost`. The executables
are static; the system must have `curl`, `tar`, `sha256sum` and systemd.
Engines are not downloaded at install time: the first run of `lhctl` (the
full-screen interface) offers a choice — llama.cpp, anorthite or both. The models of
the application's second text engine are `.basalt` packs of its own catalog
working alongside the gguf models of llama.cpp (the "Engines: llama.cpp and
anorthite" section below).

**The distribution is Ubuntu.** Development and testing are performed on
Ubuntu; on other distributions full functionality is not guaranteed — no
testing has been conducted.

### The package in the ALT Linux Sisyphus repository

ALT Linux users can install the application from the Sisyphus repository —
the rolling package repository of that distribution. The package is built
from the same sources as the GitHub releases; it is built and maintained by
an ALT Linux maintainer, so the package version may lag behind the latest
release. The package installs the `llmhostd` and `lhctl` executables into
`/usr/bin`, the bash completion for `lhctl`, and the service as a systemd
**user** unit. Engines are not part of the package — the application
installs them itself, and the first run of `lhctl` (the full-screen
interface) offers a choice of llama.cpp / anorthite / both; the image engine
installs on demand (`lhctl engine install sd`).

The installation is performed with the standard package tools of ALT Linux:

```bash
apt-get update && apt-get install llmhost
```

After the installation the service needs to be enabled and started — the
package does not do this:

```bash
systemctl --user daemon-reload
systemctl --user enable --now llmhostd
```

Updates arrive together with the system updates. The data directory is the
same as in the one-command installation — `~/.local/share/llmhost`, so the
models, the settings and the accumulated measurements move between the
installation methods without any action on your side.

### A package for Debian and Ubuntu

Every release ships a package `llmhost_<version>_amd64.deb` (the project
releases page). It installs the `llmhostd` and `lhctl` executables into
`/usr/lib/llmhost`, the `lhctl` symbolic link into `/usr/bin` and the engine
manifests; the installation needs root:

```bash
sudo dpkg -i llmhost_0.9.0-beta_amd64.deb
```

The application remains a per-user application: the data and the
configuration live in `~/.local/share/llmhost`, and the owner of the
computer registers the systemd service in their session with the command

```bash
/usr/share/llmhost/install-systemd.sh
```

The first run of `lhctl` offers an engine choice (llama.cpp, anorthite or
both), and the image engine installs on demand (`lhctl engine install sd`).
An update is the installation of the new version's package with the same
`dpkg -i` command (it is better to stop the service first: `systemctl --user
stop llmhostd`); removing the package is `sudo dpkg -r llmhost` — the user
data is not touched.

### The First Run from Scratch

```bash
lhctl status                  # the service is already started by the installer
lhctl pull qwen3              # a model: the quant will be picked for your cards
lhctl chat qwen3 "hello!"     # a conversation
lhctl                         # the full-screen interface (registry, catalog, chat)
```

The web interface is open in a browser at the Control API address —
`http://127.0.0.1:7331/`: the same sections as in the full-screen interface
(models, engine, catalog, chat, tokens, settings). It asks for the access
token once and keeps it in the browser.

## Building from Source and the systemd Service

```bash
cmake -S . -B build-linux && cmake --build build-linux -j$(nproc)
LH_LOG_STDERR=1 ./build-linux/llmhostd      # run in the foreground
./build-linux/lhctl status                  # another terminal
```

**Operation as a service** (the primary way): the systemd user unit is installed by the `scripts/install-systemd.sh` script. It writes `~/.config/systemd/user/llmhostd.service` and runs `enable --now`. Then:

```bash
systemctl --user status llmhostd
systemctl --user restart llmhostd   # after editing ports in llmhost.conf
journalctl --user -u llmhostd -f    # the journal in real time
loginctl enable-linger              # run the service at machine startup without a login
```

The unit sets `Restart=always`, so the daemon is permanently under the service's control: even a clean termination (`lhctl quit`, SIGTERM) is treated by systemd as a failure, and two seconds later it starts the daemon again. The daemon can be stopped intentionally only with the `systemctl --user stop llmhostd` command. Starting the executable by hand, through setsid or nohup, is not recommended: the process escapes the service's control.

`KillMode=control-group` means that stopping the service terminates both the daemon and all llama-server processes started by it. If the daemon terminates abnormally outside systemd, the remaining processes are terminated at its next launch; the `orphan:` lines in the journal correspond to this.

The release archive is built by the `scripts/package_release.sh [version]` script: a static build and unit tests are run, after which `dist/` receives the `llmhost-<ver>-linux-x64.tar.gz` archive, a checksum file, and the materials for the release page.

---

## lhctl: Quick Reference

`lhctl` is a console client of the Control API: it uses the same key and the same data directory as the daemon. Called without arguments, it opens the full-screen interface.

```bash
lhctl                            the full-screen interface: the model registry,
                                 card memory, the catalog, chat, tokens
lhctl status                     a status overview: video memory usage per
                                 card, models; -w — refresh in real time
lhctl models [--raw]             the model registry; --raw — ids line by line
lhctl search qwen3               search the Hugging Face catalog: the size, the VRAM
                                 estimate, whether it fits your cards (→ lhctl pull)
lhctl pull qwen3                 download a model by name: the quant for the card
                                 is chosen automatically (+mmproj and an MTP module, if
                                 present; a size estimate is printed first)
lhctl pull stop                  stop a running download: the partially downloaded
                                 file stays, a repeated pull completes it
lhctl chat qwen3                 a dialog in the terminal (streaming output, /bye — exit)
lhctl chat qwen3 "question"      one question — one answer (for scripts)
lhctl bench                      measure engine builds on a model
lhctl engine                     the engine: the fixed version, builds, statuses
lhctl engine update              a new llama.cpp release: fixing the version and installing it
lhctl engine install cuda12      (re)install the build of the fixed version
lhctl engine use cuda12          choose the build to run explicitly (auto — by hardware)
lhctl engine install anorthite   install the second text engine, anorthite
                                 (a deep fork of basalt; needs CUDA 13 cuBLAS)
lhctl load Qwen3-0.6B-Q8_0       load (a registry name or a path to a .gguf)
lhctl show Qwen3-0.6B-Q8_0       the model card: architecture, quant, context
lhctl ctx qwen3 32768            the model context set manually (auto — reset)
lhctl gpu qwen3 1                pin the model to a card (auto — reset)
lhctl precision qwen3 on         the model's precision-first mode: KV f16 and thinking,
                                 a 400 error with an explanation instead of history edits without warning
lhctl set                        the table of [general] keys and writing to the config
lhctl tokens add rag2            a named /v1 token (rm — revoke)
lhctl rm Qwen3-0.6B-Q8_0         delete a model irreversibly (together with the related
                                 files; it asks for confirmation, --yes — without asking)
lhctl image                      image generation: the status and the artist catalog
lhctl image pull z-image-turbo   download an artist (no name — the list of built-in
                                  ones; or org/repo with recipes/ and files by folders)
lhctl image rm z-image-turbo     delete an artist from disk (the daemon stops
                                  a loaded model itself; --yes — without asking)
lhctl image load z-image-turbo   load an artist (unload — stop);
                                  requests to it go through /v1/images/* of the OpenAI port
lhctl unload [model]             unload one model (or all — without a name);
                                 --force — forcibly for a busy one: interrupts
                                 all of its generations for all clients
lhctl mtp qwen3 off              model speculation: auto / on / off (like lhctl ctx)
lhctl thinking qwen3 off         model thinking: auto / on / off
lhctl vision qwen3 off           vision mode: auto (the projection is matched by name) / off
lhctl cache-type qwen3 f16       KV cache class: auto (the planner decides) / f16 / q8_0 / q4_0
lhctl draft-n-max qwen3 auto     draft depth of speculation: auto — automatic tuning
lhctl probe anorthite <model>    a dry probe of a basalt pack without loading: does it
                                 fit your cards, and with which context
lhctl vram anorthite 2048        the free video-memory reserve that a basalt model
                                 releases for its neighbors (auto — restore the
                                 regular one)
lhctl wake anorthite             bring a basalt model back into service
                                 (usually this happens by itself on a request)
lhctl metrics -w 2               engine metrics per model (a chart; without -w —
                                 one snapshot)
lhctl quit                       stop the daemon
```

**The full-screen interface.** Arrow keys and PgUp/PgDn move the selection through the model list, the data refreshes once per second, and on exit the terminal is returned to its original state. The main keys:

- `Enter` or `F3` — the model card: architecture, quant, context; `C` sets the context manually, `G` pins the card, `M` switches the speculation mode, `S` opens the settings of basalt models, and for a loaded model the card shows the actual engine launch arguments.
- `F2` — the detailed status of the loaded models, including basalt models: the layers and their placement, the draft, the KV cache.
- `F4` — chat with the model; `F5` — load the selected model; `F6` — access tokens; `F7` — the model catalog: pick an engine, then the same screen for every engine — a model list and a variants table (llama.cpp — quants, basalt — packs with probe verdicts, sd — artists with slots); `F9` — engines: the list of all with actions for the selected one.
- `F8` — unload the selected model (if it is busy generating, the interface asks to confirm a forced stop); `Ctrl-U` — unload all.
- `i` — the images section: artists, their loading, downloading and deletion; `m` — the metrics screen (the decode and prefill speeds, the share of accepted drafts — as a table and a chart).
- `Ctrl-D` — delete the model from disk; `Ctrl-X` — stop a running download (from any screen).

**Autocompletion** (bash): add `source <(lhctl completion bash)` to `~/.bashrc` — afterwards, `lhctl load <TAB>` lists the identifiers from the registry.

**Key and port resolution.** The token is taken from `token.txt` in the data directory (`~/.local/share/llmhost`). The control port is 7331 by default. Both values are overridden by the `--token` and `--port` flags or by the `LHCTL_TOKEN` and `LHCTL_PORT` variables. Answers are printed to stdout, errors only to stderr. Exit codes for scripts: **0** — success, **1** — the server is unreachable, **2** — an invalid token (401), **3** — a request error (404/500), **4** — an argument error.

---

## Model Lifecycle: Load, Retention, Unload

- **Loading** takes seconds; `lhctl status` and `/v0/status` show the model's state and the occupied video memory.
- **Video memory retention.** If a model receives no requests for longer than `unload-after-min` minutes (fifteen by default), it is unloaded from video memory automatically. This is invisible to the client: the first request loads it again, and the answer arrives with a delay of a few seconds. Every unload is written to the journal.
- **A request cancelled by the client stops the generation.** If the client drops the connection (cancels a task in an application, closes a tab), the daemon notices it and stops the generation that has become unnecessary: the model does not spend time on the abandoned request, and the slot is freed immediately. The event is written to the journal and counted by the `client_gone` metric (`GET /v0/metrics`).
- **Manual unload** — `lhctl unload` or the `F8` key: memory is freed immediately, and the model selection is kept. A model busy generating is not unloaded without an explicit decision — the request receives a refusal with an explanation. A forced stop (`lhctl unload <model> --force`; in the full-screen interface — confirmation via `F8`) interrupts all of its generations for all clients.
- On memory shortage or file damage, a record appears in the journal, and the model receives the `failed` mark in the registry. If a model does not fit in full, the planner lowers the parameters automatically before launch and records exactly what was changed.

---

## Serving Multiple Models Concurrently

The daemon keeps **several models at the same time** — as many as `models-max` sets (2 by default; `1` — keep one model, `0` — no limit) and as many as fit in video memory. The parameters of each model are computed separately.

- **Loading a second model — both stay in memory.** The states are visible in `lhctl status` and `lhctl models`.
- **When memory is short, the idle model that has not been addressed the longest is unloaded.** The event is recorded in the journal. The unloaded model is loaded again by its next request.
- **Model selection by every request.** In an OpenAI request this is the `model` field. The list of names is returned by `GET /v1/models` and `lhctl models --raw`. If the field is empty, the last loaded model answers.
- **Parallel requests.** One model can serve several clients at the same time. The `parallel` key (1 by default) sets the number of simultaneous requests. The model's context is divided evenly between them, and the memory budget is recomputed so that everything fits.
- **Embedding models** (vector representations of text). Families such as BERT (nomic-embed, bge, e5, gte) are recognized by architecture; requests to them are served through `/v1/embeddings`. They do not take part in chats.

---

## Daemon Orchestration (harness)

The daemon operates in the harness mode: the decisions about which model to load, onto which card and when are made by the daemon, not by the engine. For each model in video memory a **separate** llama-server process is started, and the built-in proxy — a server that accepts client requests and passes them to the engine processes — distributes the requests by the `model` field.

This is chosen because the built-in router of llama.cpp changes from release to release, and every engine update would require verifying its behavior anew. In the harness mode the engine is replaced with a new version without any change to the daemon's logic: the placement plans, the unloading of unoccupied models, speculation, image work and the manual context remain as they are.

Rules for several users:

- **A busy model is not unloaded.** While a generation is running, the model is not touched, no matter where another request came from. `lhctl unload` and `POST /v0/unload` for a busy model return a refusal with an explanation. The exception is one and explicit: `POST /v0/unload` with `"force": true` (or `lhctl unload <model> --force`) unloads the model forcibly, interrupting all of its generations for all clients.
- **When memory is short, only unoccupied models are unloaded.** If the new model lacks memory, the daemon unloads idle models and loads the new one.
- **If busy models hold the memory, the request waits.** It joins a queue and is executed as soon as one of the models finishes its work and is unloaded. If the wait exceeds `queue-ttl` seconds (180 by default), the client receives a 504 response with an explanation. The number of requests that may wait for one model is set by `queue-depth` (16 by default). The queue state is reflected by the `llmhost_queue_depth`, `llmhost_queue_wait_ms` and `llmhost_queue_timeouts_total` metrics on `GET /v0/metrics`.
- **After a daemon restart the models are restored.** The list of models that were in video memory is saved in `state.json`.

Keys: `queue-ttl` (a zero value forbids waiting: when a model is busy, an immediate refusal with an explanation) and `queue-depth`. Both apply without a restart.

---

## Multi-GPU Configurations

The daemon detects all video cards through NVML (the NVIDIA management library) and places the models automatically.

A model's primary card is the fastest one on which it fits in full. Cards are sorted by computational power: compute capability first, and on a tie, by memory size. Cards on which the model does not fit in full are excluded from consideration.

If at the moment of loading the chosen card does not have enough free memory, the next card with sufficient capacity is taken. Manually set `main-gpu` and `tensor-split` take priority over this choice.

A model that fits no single card is distributed across all cards at once. A dense model (not MoE) that exceeds the **total video memory of all cards** operates in the hybrid mode: the layers are spread across the cards proportionally to their memory, and the part that did not fit stays in system RAM. For MoE models, the experts are moved to system RAM. If the computation shows a heavy model lacks room, the idle models are unloaded automatically.

- The fit is estimated for the card chosen for the model. The memory of each card is shown by `lhctl status` and `GET /v0/status` (the `gpus` array); `lhctl models` names the card of each model, and the value −1 means distribution across all cards.
- Binding to a card is set with the `main-gpu` key in the model's `llmhost.conf` section. It is a preference, not an order: if the model does not fit in full on the named card but fits on another, the daemon moves it and writes to the journal: «пин карты N не вмещает модель целиком — целиком на карту M» (a literal journal line, in Russian: "the binding of card N cannot hold the model in full — the model goes in full to card M").
- `tensor-split` sets the card shares explicitly and is executed exactly as specified. The same key sets the partial placement of layers in system RAM on a card with a small capacity, for example `main-gpu = 0` and `tensor-split = 1,0`. When the generation speed is limited by the processor, speculation gives the largest gain (see the "Overriding Parameters per Model" section).
- Two models can be bound to one card. They can work at the same time only if both fit; otherwise the first stays in video memory and the second receives the `failed` mark. The first is not unloaded automatically in this case.
- The engine is started with the `CUDA_DEVICE_ORDER=PCI_BUS_ID` variable. Without it, CUDA numbers the cards by speed, and a binding by number may land on a different card.

On a test configuration with two cards (a 3060 with 12 GiB and an RTX PRO 4000 Blackwell with 24 GiB, measured 02.10.2026), Qwen3.8-27B Q4_K_XL delivered 23 tok/s in the split mode and 36 tok/s with a native MTP module. A 30B-A3B MoE with experts in system RAM delivered 26 tok/s. The catalog estimates fit by the total capacity of all cards.

---

## Adding and Removing Models

The model directory is a plain folder on disk (`models-dir`); llmhost watches its contents on its own.

- **Placing a `.gguf` file into the directory** (a manual download or copying from another computer): within a few seconds the model appears in the registry and in the API list. No restart is required, and the loaded models are not touched. A llama.cpp file group such as `…-00001-of-00004.gguf` is one model, not a separate entry per part.
- **Deleting a file manually** — the model likewise disappears from the registry.
- **`lhctl rm`** (or `Ctrl-D` in the full-screen interface) deletes a model together with the related files: the vision projection, the MTP module and all parts of the group. There is no recycle bin: deletion is performed immediately and irreversibly. The command asks for confirmation; the `--yes` flag disables it as well. A loaded model is unloaded automatically before deletion.

---

## Engines: llama.cpp and anorthite

The primary text engine is llama.cpp: the daemon runs every model as its own
process, plans the card layout and tunes the load shape. The second text
engine, anorthite, places the model across the cards itself, while the daemon
controls which models are loaded and how they share video memory.

anorthite — a deep fork of basalt that surpasses the original project in
older-card support: Ampere cards (RTX 30 series) and newer, including Ada
(RTX 40 series), work as the primary or the second card, and the placement
plan for pairs of different cards is refined; for older generations use the
llama.cpp engine. It installs on demand — with `lhctl engine install
anorthite` or by the choice at the first run. Installation needs the cuBLAS
library from CUDA 13.
Card generation support is backed by acceptance measurements (December
2026; the same reference request, two runs per
configuration; the speed is the average generation rate after prompt
processing):

| configuration | model | tokens per second |
|---|---|---|
| RTX PRO 4000 Blackwell, the model fully in VRAM | Gemma-4-12B (13.4 GiB pack) | 47.7 |
| RTX PRO 4000 Blackwell, all weights in host RAM | Gemma-4-12B (13.4 GiB pack) | 47.7 |
| RTX 3060, part of the weights in host RAM | Gemma-4-12B (13.4 GiB pack) | 0.7 |
| RTX 4070, part of the weights in host RAM | Gemma-4-12B (13.4 GiB pack) | 4.6 |
| RTX PRO 4000 Blackwell as main, RTX 3060 as second, MoE pack | Qwen4-35B-A3B NVFP4 (32 GiB) | 177.4 |
| RTX 3060 as main, RTX PRO 4000 Blackwell as second, MoE pack | Qwen4-35B-A3B NVFP4 (32 GiB) | 43.8 |
| RTX 4070, MoE experts in host RAM | Qwen4-35B-A3B MXFP8 (57.6 GiB) | 54.8 / 98.3 |

What the measurements show. On a fast machine, moving weights into host
RAM costs nothing: a full offload runs at the same speed as the model in
VRAM, so the VRAM boundary need not be treated as a design limit. In a
pair of different cards the order decides: the same pair produces 177.4
and 43.8 tokens per second depending on which card is the main one; the
main card must be the faster one, the second holds the cold weights. The
RTX 3060 + RTX PRO 4000 Blackwell pair on an MoE pack places the experts
entirely into the VRAM of both cards, without host RAM copies. The RTX
3060 speed under offload is set by that machine's bus (the measurement
was taken on a card connected behind the chipset; on a card wired
directly to the CPU the number differs). Ada cards (RTX 40 series) are
confirmed by the acceptance run on an RTX 4070 (a separate machine, a
PCIe 4.0 bus): the engine loads and serves both packs, and the answers
are coherent. On a 12 GiB card part of the weights always lives in host
RAM, and its speed is set by the bus the same way as on the RTX 3060:
Gemma-4-12B delivers 4.6 tokens per second. For the MoE pack the number
is given for both runs: 54.8 tokens per second on a cold expert cache
and 98.3 on a warm one — the speed grows as the engine works, with
speculation active.

The basalt models are `.basalt` packs: a single file that carries the
weights together with the speculation draft and the image module, when
those are provided. The official catalog is eleven repositories; a pack is
downloaded from the full-screen interface catalog (the F7 key) or with
`lhctl pull basalt:jesdga/Qwen4-35B-A3B-Basalt`. Before anything is
downloaded it is clear whether the pack fits: every catalog variant carries
a probe verdict (fits entirely / fits with part of the experts in RAM /
does not fit), and `lhctl probe anorthite <model> [--context N]` prints the
full placement plan without loading.

A basalt model is served under the `b-<pack name>` id through the same
routes as the llama.cpp models: chat over the OpenAI-compatible API, the
`/v1/models` and `/v0/models` lists, the `/v0/load` load. The `b-` prefix
separates the packs from the gguf models. The model understands images when
the pack carries the image module: it is enabled by the `vision` setting —
the V key in the card or in the `S` settings panel; packs without the
module do not show this setting.

The idle behavior differs from llama.cpp. After `anorthite-idle-min` idle
minutes (fifteen by default) the model releases video memory while the
process and the conversations remain: the first request continues the
dialogue without re-processing the history, and returning the model to
service takes about half a minute. A full stop is a separate step,
`anorthite-idle-stop-min` (disabled by default). The model can be brought back
earlier with `lhctl wake anorthite` — usually the first request does it by
itself. A daemon restart restores the loaded basalt model.

A basalt model yields video memory to its neighbors. The `vram-elastic = on`
setting enables the segmented expert cache: when the daemon loads a
llama.cpp model onto the same card, it first compresses this cache down to
the set reserve, then puts the basalt model into the idle mode, and only as
a last resort stops it. The reserve is set with `lhctl vram anorthite 2048`
(keep 2048 MiB free) and cleared with `lhctl vram anorthite auto`.

The settings of an individual pack go into the `llmhost.conf` section with
its name (`kv` — the KV cache class, `spec` — the number of speculation
drafts) or into the card settings panel (the S key); the full list of
settings is in [docs/API.md](docs/API.md), route `/v0/models/family-setting`.
The contract for connecting a new engine without changing the daemon code is
described there too, next to the `/v0/engine/anorthite` route; practical
details are in [docs/CLI-linux.md](docs/CLI-linux.md), section "anorthite".

## Images: the Artists Catalog

![The Images screen: artists with their sizes and generation recipes; the I key installs or updates the engine](tui-images-0.7.0.png)

Images are generated by the second engine, sd-server, with its own model directory: `diffusion_models/`, `text_encoders/`, `vae/`, the recipes `recipes/*.json` and the bindings `llmhost-image.json`. The engine is not part of the distribution — the application installs it itself. The command **`lhctl engine install sd`** downloads the ready archive (the executable, the recipe set and the license of the original project), verifies its SHA256 checksum, unpacks it into `engine/sd/` next to the llama.cpp engines, and records the installed version. Until the engine is installed, an attempt to generate an image or to download an artist ends with a clear message naming the installation command; in the full-screen interface, the same installation is started by the `I` key on the images screen. The ready archive is built for CUDA (Ampere and newer cards, via PTX) and for Linux only; updating means running the same command again, and the loaded artist must be unloaded for the time of the installation. Artist downloads use the same mechanism as language model downloads:

- **`lhctl image pull <name>`** — download an artist from the built-in catalog (without a name — the list is shown). The catalog entries point to concrete files in existing Hugging Face repositories: the quantized diffusion models and encoders are taken from unsloth, the VAE — from the Comfy-Org repositories. The SHA256 checksum is verified, and an interrupted download resumes. The files are laid out into their folders, and the binding and the recipe are written automatically — the model immediately appears in `lhctl image` and in the `/v1/images/models` list.
- **Your own source** — an `org/repo` repository whose files are laid out in the accepted folders: exactly one `recipes/*.json` (the sd-server format) and one file each in `diffusion_models/` (`.gguf`), `text_encoders/` (`.gguf`) and `vae/`.
- **`lhctl image rm <name>`** — delete an artist from disk: the files of all its components, the recipe if nobody else needs it anymore, and the binding record. The daemon stops a loaded model itself. Confirmation is requested; `--yes` disables it.

Editing by a reference image (`/v1/images/edits`) is available only to models whose recipe lists the `ref_images` feature in the `features` field. The engine reads the same field itself: whatever it does not declare is considered unsupported. A request to a model without this feature receives a `400` response with an explanation, and the engine is not even started for it. There is a second condition as well: if the model's recipe declares the `llm_vision` slot (a vision projector that the engine requires when the text encoder is a separate GGUF file, as with qwen-image-2.1), that projector must be downloaded. `lhctl image pull <name>` downloads it and adds it to the binding; until then, an editing request also receives a `400` response with an explanation, without starting the engine. The model's readiness for editing is visible in `lhctl image` (the "editing" marker).

In the model list (`GET /v1/models`), artists are shown with the `img-` prefix in the identifier and with the fields `owned_by: llmhost`, `kind: image` — this is how a client tells them apart from the language models. The `model` field of a request accepts both `img-<id>` and plain `<id>`: the prefix is optional. If the field is empty and the `image-model` key is set, the artist named in it is loaded automatically. An artist works on its own card (`image-gpu`; for a specific artist the card can be set with the `main-gpu` key in its `<id>` section) and shares video memory with the language models under the common rules: whatever is busy generating is never unloaded.

---

## Overriding Parameters per Model

Automatic tuning gives the optimal result in most cases. When individual values are needed, a section for the model is created in the same `llmhost.conf`. The section header is the file name without `.gguf`. Changes take effect within a few seconds; no restart is needed:

```ini
[Qwen3.8-27B-UD-Q4_K_XL]
main-gpu = 1
cache-type = q8_0
ctx-size = 65536
system = You are a duty assistant. Answer briefly.
```

A comment is a whole line starting with `#` or `;`. The old `model_overrides.json` is read only if `llmhost.conf` is absent.

| Key | Meaning |
|------|-------|
| `ctx-size` | the model's context size (divided evenly between the simultaneous `parallel` requests) |
| `n-gpu-layers` | how many layers to place on the GPU (0 — as the planner computed) |
| `main-gpu` | the number of the card to place the model on (0, 1, …); −1 or empty — automatic choice |
| `tensor-split` | the card shares under distribution; for example `0,1` — everything onto card 1 |
| `cache-type` | the KV cache: `f16` / `q8_0` / `q4_0`. Left unset, the planner picks the class: q8_0 when the uncompressed f16 cache does not reach the model's training ceiling. A manual value overrides both the high-accuracy mode and the layouts (the dense layer split and the partial expert placement both size the cache by it); the `lhctl cache-type` command |
| `mtp-mode` | speculation for this model: `on` and `off` switch it on and off unambiguously — regardless of the draft-acceptance watchdog and the presence of an MTP module; `auto` — the common `mtp-mode` key from `[general]` decides (the override is reset) |
| `system` | the system prompt for requests that lack one |
| `model-draft` | the draft for speculation (an identifier, a name or a path) |
| `spec-type` | the speculation type: `draft-simple` (the default), `draft-mtp`, `eagle3`, `ngram-*` |
| `draft-n-max` | the draft depth of this model — how many drafts the engine proposes per generation step (`0`–`64`). A value set by hand is passed to the engine as is and disables the automatic selection for this model; unset — the automatic selection applies (see "Draft depth selection"). The `lhctl draft-n-max` command, the N key in the card |
| `draft-card` | `spare` — place the file-based `draft-simple` draft on the spare card. The purpose is to free the video memory of the main model; the draft's speed on a weaker card is usually lower. Not applied to an MTP draft: it must reside on the main model's card (they share the KV cache computation graph), and moving it breaks the load |
| `expert-card` | `spare` — place part of the MoE expert blocks on the spare card when the experts are fully moved to the processor (`exps=CPU`); does not act on partial placement (`n-cpu-moe`) |
| `moe-cache-mib` | the size of the hot-expert MoE cache of **this** model. Three values — three decisions: `N` — set the size in MiB for exactly this model; `0` — forbid the cache for it (the planner places the experts statically); `-1` — return to the common `moe-cache-mib` key from `[general]` (there `0` — off, `N` — for everyone, `-1` — automatic selection), that is, delete the key from the section. An explicit prohibition and the absence of one's own decision are different things: models have different optima — on a long context the cache may not pay off, while for small frequently used expert sets it does |
| `thinking-mode` | this model's thinking mode: `auto` — the engine determines it from the request template, `on`/`off` — switches it on or off by force (the `--reasoning` flag); the `lhctl thinking` command, the T key in the card |
| `vision-mode` | work with images for this model: `auto` — the mmproj vision projection is attached when its name matches the model's name, `off` — the model works without the projection; the `lhctl vision` command, the V key |
| `precision-first` | the precision-first mode for this model: `on` — the KV cache is forced to f16 (an explicit `cache-type` takes precedence), thinking is enabled, a context overflow — a 400 response with an explanation instead of editing the history without warning, a doubled retention time; `off` — the regular mode. The `lhctl precision` command, the P key; the link with `thinking-mode` is described in the "Key Capabilities" section |
| `ubatch` | the physical batch size (ubatch) of this model: `128`–`16384`; unset — the common `ubatch` key from `[general]` applies. The compute buffer scales with the batch size, and for hybrid models with a long context it is substantial: at a context of about one million tokens, reducing the batch from 2048 to 512 frees about 15 GiB of video memory (measured on a sparse-attention model), which is exactly how a one-million context fits on a 24 GiB card — with the value 512. The value also reaches the planner: the memory plan is computed for the same batch the model will run with. A value above 2048 also raises the engine's logical batch; otherwise the engine limits the physical batch to the logical one (2048). When the value is set neither here nor in `[general]`, the engine runs with a batch of 512 while the planner reserves the buffer as for 2048, so for long contexts the value is set explicitly |

**Speculation.** For models with built-in MTP (Qwen3.6/3.5, GLM-4.5 and similar), the speed-up is enabled without any keys: the `nextn_predict_layers` marker is read from the GGUF file, and speculation operates in the `draft-mtp` mode.

If the model's Hugging Face repository has a native MTP module (the `MTP/` subfolder), `lhctl pull` downloads the quant-matched file together with the model, and at load time it attaches itself. If there was no room for the module, the load repeats without speculation. The switch-off is `mtp-mode = off` in `[general]`. An incompatible pair does not load and reports the reason.

**Draft depth selection.** A model with an MTP draft receives, at load time, the value of the engine's `--spec-draft-n-max` key — how many drafts are proposed per generation step. The engine's default is 3, and it is clearly not the optimum: in the measurement of 05.12.2026 (engine b12974, a 24 GiB card) the gemma-4-12b model delivered 124 tok/s at depth 3 and 374 tok/s at depth 24 (×3.0), and Qwen3.8-27B delivered 94 tok/s at depth 3 and 174 tok/s at depth 12 (×1.9). The value is selected automatically: the model runs at the starting depth of 12 from `[general] draft-n-max`, the readings for this depth are taken from the counters of the running model (tokens per decoding step and step time), and the remaining depths are tried one per idle window. The decision is made by tokens per millisecond of a step, not by the share of accepted drafts — this share is always higher at a small depth. The found depth is stored in the model's profile, applied at the following loads and survives a daemon restart; a change of the engine version starts the selection anew. A manual value is set with the `lhctl draft-n-max <model> auto|0…64` command or the N key in the card of the full-screen interface and disables the selection for this model; the `draft-n-max` key in `[general]` with the value `0` disables it for all models.

The draft can be an MTP module, a smaller model of the same family, or a model set manually. The draft is always placed on the video card **in full**, including the output layer, and does not depend on how many layers of the main model fit on the GPU.

This matters under partial placement of the model. A measurement of 06.10: a 27B model on a 12 GiB card (24 of 65 layers on the GPU, generation limited by the processor) delivered 3.6 tok/s without speculation and 8.3 tok/s with an MTP module (×2.3). A 30B MoE with experts in system RAM and the manually set pair `model-draft = Qwen3-0.6B-Q8_0` accelerated from 29.8 to 37.2 tok/s (×1.25). If there is no native MTP, a draft from the same family with a shared tokenizer will do, set with the `model-draft` and `spec-type = draft-simple` keys.

**The draft-acceptance watchdog.** The share of accepted draft tokens varies from request to request — even on a single model it ranges from 0.64 to 0.98. On an unsuccessful request, speculation may turn out slower than ordinary generation.

The daemon reads the statistics from the engine process journal; the observation window is counted over the accepted and generated counters. If acceptance stays below `draft-accept-floor` for three windows in a row and each window has gathered at least `draft-accept-min-tokens` draft tokens, the automatic draft is disabled, and the model restarts without speculation — until the next daemon restart. The decision is made only in idle time and only when a single model is in video memory. A manually set `model-draft` is not disabled — a warning is written to the journal.

The exception is Qwen3.8-Flash-Next: on real text its native MTP module steadily delivers an acceptance share of 0.32–0.41 across all five checked variants of the model conversion (the quant and the source of the module do not affect this). The watchdog disables such a draft itself, and without speculation the model works faster.

---

## Planner Adaptation and VRAM Headroom

A formula-based fit estimate gives only an approximation: the error reaches a gigabyte because of MoE work buffers, hybrid architectures and the NVFP4 format. The daemon therefore **refines the computation on actual loads**.

After every successful load, it measures through NVML how much video memory the model actually occupied and records the difference between the fact and the sum of the weights with the KV cache into `model_profiles.json`. A separate record is kept for each launch shape: whether the output layer is on the card or in system RAM, the cache type, the ubatch size, the engine class, whether the experts are moved to system RAM, how many layers are distributed. The record scales to a different context size, and the next load is planned from it already.

If the computation denies the output layer a place on the card, the daemon still tries to load the model with it. When memory is really insufficient, the model restarts without it on the card, and the failure is remembered. The `profiles:` lines in the journal correspond to these events. The profiles file can be deleted — the planner will then start accumulating anew.

On forms whose measurement has not been taken yet, the memory overhead can be named by the **plan corrector** — a linear model trained on this machine's "predicted/actual" pairs. The policy is set by the `planner` key in `[general]` and applies without a restart: `heuristic` — the analytic computation only, while pairs accumulate (the default); `hybrid` — the corrector answers on every plan without a measurement; `auto` — the daemon runs the corrector's cycle itself: it accumulates pairs, trains the model once there are enough of them (at least 30 loads of the current engine release and at least 8 distinct forms), verifies it on held-out loads and enables it, and disables it again when accuracy degrades on fresh loads, until the engine release changes.

The corrector's prediction applies only within trusted bounds: no further than ±3 GiB from the analytic computation and inside the 64 MiB…8 GiB band; a measured profile wins over the corrector. Pairs are written to `planner_pairs.json` at any value of the key, the corrector's model to `planner.model`, the phase of the cycle to `planner_auto.json`; the policy and the phase are visible in `/v0/status` (the `planner` block).

When planning, the daemon always leaves a **1.5 GiB reserve** on the card. llama.cpp's own fit verification is disabled in that case with the `-fit off` flag, and the reserve replaces it. The reserve covers the initialization of CUDA contexts on neighboring cards (the library initializes every visible card, and on a nearly full one this makes launching unreliable) and the consumption peaks of image processing. The computation includes the entire load on the card: the vision projection and the draft are placed on it together with the weights.

The volume of MoE experts is read exactly: from the GGUF tensor list, the tensors with "exps" in their name are summed, rather than a percentage of the file being taken. Both the check "will system RAM suffice" and the budget of the model part remaining on the card depend on this sum.

For partial placement of the experts, the list is read by blocks: in some families the first blocks contain no experts, and an "evenly per layer" division would overstate the transfer volume. The transfer is performed with the engine's regular `--n-cpu-moe` flag.

The "experts in system RAM" shapes, partial expert placement and partial distribution of dense models are profiled as well. The memory they occupy consists of two parts: video memory is taken from the measurement, system RAM — from the known file size.

---

## Automatic Parameter Tuning

The feature is enabled by default (`auto-params = true`). Before each model is launched, llmhost performs the following.

- Chooses the **context** as large as possible for this model and your cards, rather than a fixed minimum: for modern models this is tens of thousands of tokens. The SWA windows are read from the GGUF metadata: in gemma-4, the local layers do not reduce the context of the global ones.
- **Compresses the KV cache** to `q8_0`, but only if the uncompressed cache does not allow a reasonable context to be placed. On small models, compression would reduce the speed by a few percent without benefit. If the context is set manually (`ctx-size`) and the uncompressed cache fits into it, compression is not enabled: on f16, decoding is faster and the quality is higher.
- For **MoE models with limited memory**, partial placement of the experts is checked first: the first few blocks are moved to system RAM, and the rest stay on the card. Every block kept on the card saves the exchange with system RAM on every token. If the variant does not fit or system RAM is insufficient, the experts are moved in full.
- **Takes into account where the model is read from.** From a local disk, the file is read lazily, as needed. If the model resides on a network disk, llmhost reads the file sequentially into the page cache once after startup: otherwise the first minutes of generation would stall on cold pages.

Every choice is visible in `/v0/status` (the `auto` block) and in the journal. If the automation is not needed, set `auto-params = false`: the plan is built without the automatic steps (KV compression, experts in system RAM, warm-up), and the number of layers on the GPU is taken from `ngl`. The `ctx` value in `[general]` is the **floor of the plan**, not an exact assignment: the planner will not drop the context below this value, but it will not shrink a model that fits within its maximum either (in practice, `ctx = 8192` with `auto-params = false` yields the same 40960 for qwen3-0.6B). The context can be set exactly for a separate model with the `lhctl ctx <model> <n>` command (the `ctx-size` key in its section): the value sets the planner's budget and works as the same lower bound; it cannot cap the model from above.

Video memory data on NVIDIA cards is taken from NVML; the free VRAM matches `nvidia-smi` within the telemetry error.

---

## Connecting Client Applications

An application with OpenAI API support requires three parameters.

> **The full API contract** — the ports, the key, the endpoints, the error shape and the compatibility guarantees — is in [API.md](API.md). A quick check of the contract on a running server: `python3 tests/api_e2e.py --quick`. The comparison with Ollama — [vs-ollama.md](vs-ollama.md). The measurements are reproduced by the `bench_vs_ollama_linux.py` script.

- **Address (base URL):** `http://127.0.0.1:7330/v1`
- **API key:** the contents of `token.txt` in the data directory. The same key is shown by `GET http://127.0.0.1:7331/v0/credentials`.
- **Model name:** a concrete name from `GET /v1/models`, for example `Qwen3-0.6B-Q8_0`. If not specified, the last loaded model answers.

A check from the command line:

```bash
TOKEN=$(cat ~/.local/share/llmhost/token.txt)
curl http://127.0.0.1:7330/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"model":"any","messages":[{"role":"user","content":"Hello!"}]}'
```

The same operations through `lhctl` — the token and the port are determined automatically:

```bash
lhctl status
lhctl models --raw
lhctl load Qwen3-0.6B-Q8_0
```

For scripts there is the Control API on port `7331`, with the same key. State — `/v0/status`, the model list — `/v0/models`, loading and unloading — `/v0/load` and `/v0/unload`, the catalog and downloads — `/v0/catalog/search`, `/v0/catalog/model`, `/v0/pull` (start, status and stop — `DELETE`), the engine measurement — `/v0/bench`, the key — `/v0/credentials`, metrics — `/v0/metrics`, shutdown — `/v0/quit`.

Private Hugging Face repositories: put your token into the `HF_TOKEN` variable before starting the daemon.

**Security.** By default both APIs listen on `127.0.0.1` and require a Bearer key. The `token.txt` file is created automatically, the permissions are 0600, and the key is cryptographically random. Browser clients are granted CORS only from `localhost` and `127.0.0.1`. An external frontend is added to `cors-origins`.

**Service on a local network:** `openai-bind = 0.0.0.0` and `openai-port = 5050` in `[general]`. The OpenAI port listens on all interfaces. A Bearer key is then enforced: there is no open API without a key. The Control API always remains on localhost.

---

## Settings: llmhost.conf

The single configuration file is `llmhost.conf` in the data directory, INI format. The `[general]` section holds the general settings; the remaining sections are overrides per model (described above). The file is edited by hand, through `lhctl set`, or through the API (`GET` and `POST /v0/settings`). The `lhctl ctx`, `lhctl engine use` and `lhctl engine update` commands write their values here as well.

Most keys apply **without a restart**: the daemon watches the file and within a few seconds gracefully restarts the engine processes with the new values. The ports, `openai-bind`, `openai-auth` and `cors-origins` take effect only after `systemctl --user restart llmhostd`.

```ini
[general]
models-dir = /data/models
ctx = 4096
```

The main `[general]` keys. The full table — `lhctl set` and [CLI-linux.md](CLI-linux.md), section 6.

| Key | Default | Meaning |
|------|-----------|-------|
| `openai-port` | 7330 | the OpenAI proxy port (restart) |
| `control-port` | 7331 | the Control API and lhctl port (restart) |
| `openai-bind` | 127.0.0.1 | `"0.0.0.0"` — access from the local network; a Bearer key is then mandatory (restart) |
| `openai-auth` | true | require a Bearer key on port 7330 (restart) |
| `cors-origins` | — | trusted origins (Origin) for CORS, comma-separated (restart) |
| `queue-ttl` | 180 | how many seconds to wait in the queue; 0 — do not wait |
| `queue-depth` | 16 | the maximum number of requests waiting for one model |
| `models-max` | 2 | how many models to keep in video memory (0 — no limit; the extras are unloaded — first those not addressed the longest) |
| `parallel` | 1 | the number of simultaneous requests per model (the context is divided between them) |
| `auto-params` | true | automatic tuning: the largest possible context, KV q8_0, distribution across the cards |
| `ctx` / `ngl` | 4096 / 999 | the manually set context and the number of layers on the GPU (with `auto-params = false`) |
| `ubatch` | 0 | the physical batch size (ubatch) of llama-server; 0 — the engine's default |
| `unload-after-min` | 15 | the idle minutes before unloading; 0 — never |
| `gpu-pin` | true | place the model on the fastest card it fits in full; if free memory is scarce there — on the next one |
| `auto-draft` / `mtp-mode` | true / auto | speculation: a smaller model of the same family or an MTP module (`auto\|on\|off`) |
| `draft-accept-floor` | 0.5 | if the share of accepted draft tokens stays below this threshold for three windows in a row, the automatic draft is disabled and the model restarts without it; 0 — disable the watchdog |
| `draft-accept-min-tokens` | 1000 | a window in which the draft proposed fewer than this many tokens is not counted by the watchdog |
| `draft-n-max` | 12 | the starting MTP draft depth until the automatic selection has gathered its readings (see "Draft depth selection"): the engine's default is 3 drafts per step, and on the measured models the found depth wins by ×1.9–3.0. A depth found by the automatic selection takes precedence over this key; `0` — do not pass the flag to the engine and disable the selection. A manual value in the model's section takes precedence over everything |
| `models-dir` | `<data>/models` | the GGUF model directory |
| `engine-build` | — | the engine build (`cuda12`, `cuda13` or `vulkan`); empty — chosen by the hardware |
| `engine-release` | — | the fixed engine version (`b13411` in the shipped manifest); written by the `lhctl engine update` command |
| `llama-server` | — | the path to llama-server; empty — the installed engine is used |
| `moe-cache-mib` | 0 | the size of the hot-expert MoE cache in video memory: `0` — off, `N` — the size in MiB, `-1` — the planner picks the size itself. The size is included in the plan: a tight model gets less, and there will be no memory overflow |
| `planner` | heuristic | the plan corrector's policy — refining the memory overhead on forms without a measurement (details in "Planner Adaptation and VRAM Headroom"): `heuristic` — the analytic computation, while "predicted/actual" pairs accumulate; `hybrid` — the corrector answers on every such plan; `auto` — the daemon enables the corrector itself once there are enough pairs and disables it when accuracy degrades; applies without a restart |
| `quality-verifier` | — | the verifier model: it runs the same verification tasks as the model being checked, and its answers must match the checked model's answers; a disagreement is a sign of a reasoning error. Empty — quality is treated as "not measured" |
| `extra-args` | — | additional flags of every llama-server process, space-separated, exactly as written (for experimental builds and flags not yet in a stable release); the meaning of the flags is decided by the engine they are passed to |
| `lang` | auto | the interface language: `auto` — by the machine locale (a Russian one → Russian, any other → English), `ru`/`en` — forced; applies without a restart (the `lhctl` interface and the daemon's replies to the client) |
| `image-gpu` | 0 | the card of the image engine; a separate artist can be given its own with the `main-gpu` key in its `<id>` section — it takes precedence over the common one |
| `image-model` | — | the artist loaded automatically on a `/v1/images/*` request without a `model` field; empty — manual loading only |
| `image-idle-min` | 15 | the idle minutes before the image engine is stopped; 0 — never |
| `image-models-dir` / `image-engine` / `image-extra-args` | — | the image model directory / the path to sd-server (empty — `engine/sd/`) / additional sd-server flags, exactly as written |

### Rolling Back an Experimental Engine

If a model runs on a third-party engine build (the `llama-server` key points to it and `extra-args` sets its flags) and something goes wrong, returning to the stock release takes seconds and requires no reinstallation:

```ini
[general]
llama-server =
moe-cache-mib = 0
extra-args =
```

The daemon will apply the keys without a restart, and the next request to the model will load it on the engine of the installed release. The third-party build resides in a separate directory and does not interfere with `lhctl engine update`; when the stock engine is updated and gains the needed capabilities, the third-party build and the additional flags can simply be deleted.

The working state (`last_model`, `mtp_choices`) is stored separately, in `state.json`, not in the configuration. Settings from the old `config.json` are migrated automatically at the first start of the new daemon.

---

## Metrics for Prometheus

`GET /v0/metrics` on the Control API (with the same Bearer key) returns text in the Prometheus format: requests, volume and errors per model, tokens from the responses, durations, the smoothed speed in tokens per second, the video memory usage of the cards, and the current states of the models.

The scraper is configured in `prometheus.yml` with a `bearer_token`. For clients on a local network this is the primary observation point instead of searching `log.txt`.

---

## Troubleshooting

- **Journals.** `journalctl --user -u llmhostd -f` and `log.txt` in the data directory (1 MiB rotation). For a problem report this information is useful first of all: the versions, the parameter choices, the refusal reasons, the unloads and the `orphan:` lines.
- **"The port is busy."** Ports 7330 or 7331 are already occupied by another process. Change the port in `llmhost.conf` and run `systemctl --user restart llmhostd`.
- **The model "does not fit."** Choose a lighter quant in the catalog — the variants are sorted in ascending order — or a model of a smaller size. Each variant states the required amount of video memory.
- **"The repository was not found, is private, or a token is required."** The repository is private. Obtain a free token at huggingface.co and set `HF_TOKEN`.
- **"The second daemon does not start."** The daemon is already running: one instance per data directory is allowed, and this is enforced by the pid file lock.
- **The engine is "not the one" after an application update.** The fixed version is stored in `engine-release` and survives the updates. The difference between the fixed and the actually installed version is visible in `lhctl engine status` — the `installed_release` and `mismatch` fields.

---

## Documentation

- [CLI-linux.md](CLI-linux.md) — a practical reference: the full-screen mode, all lhctl commands, curl examples for the Control API, the config, diagnostics.
- [API.md](API.md) — the full contract of the OpenAI-compatible API and the Control API.
- [vs-ollama.md](vs-ollama.md) — measurements and the comparison with Ollama.
- [RELEASE_NOTES.txt](../RELEASE_NOTES.txt) — what is new in the current release.

---

## License

Starting with 0.7.0 the project is distributed under the **GNU Affero General Public License v3.0 only** (AGPL-3.0-only; the full text is in [LICENSE](../LICENSE)). Free use, study, modification and redistribution are permitted — including business and legal-entity use; the one essential requirement is that derivatives and combinations remain under AGPL-3.0 with the source open, and that a modified version offered over a network has its source offered to the users of that network (section 13 of the license). "Only" means that future revisions of the license do not apply to the program — version 3 only. The canonical text is the English original in LICENSE; translations (including the Russian one) are unofficial.

The license history of the project: releases up to and including v0.6.0-beta11 were distributed under the dual GNU GPL (v2 — personal, v3 — business); the v0.6.0-beta12 — v0.6.0-beta23 line — under the proprietary license v1.2 (personal non-commercial use and modification without agreement, everything else — by written permission of the copyright holder). License terms are irrevocable: copies already received remain on the terms they were received on. There is one request to the users — do not use the software to do harm: whatever is unlawful in any applicable jurisdiction is outside the spirit of the project.

The llama.cpp engine is distributed under the MIT license (github.com/ggml-org/llama.cpp). It is not part of the distribution: the engine is installed separately (during the application installation or with the `lhctl engine install` command) and remains under its own license. The image engine sd-server (stable-diffusion.cpp) also carries the MIT license: it is installed separately (`lhctl engine install sd`), and the original project's license is included in its archive. Neural network models are third-party content: their terms are determined by their copyright holders; the project's license does not extend to them.
