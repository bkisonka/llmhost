# llmhost

[![Pacote no repositório Sisyphus do ALT Linux](https://repology.org/badge/version-for-repo/altsisyphus/package:llmhost.svg)](https://packages.altlinux.org/en/sisyphus/srpms/llmhost/)

> Outros idiomas: [Русский](../README.md) · [English](README.en.md) · [中文](README.zh.md)

O llmhost destina-se à execução local de modelos de redes neurais na sua máquina, sob o sistema operacional Linux: grandes modelos de linguagem (LLM) e geração de imagens. São garantidos a privacidade e a possibilidade de operação em ambiente autônomo. Trata-se de um wrapper sobre o llama.cpp e o stable-diffusion.cpp que, utilizando parâmetros de execução otimizados e calculados automaticamente, permite alcançar a mais completa utilização dos recursos do sistema e aumentar significativamente a velocidade de inferência.

O aplicativo é composto de duas partes. O `llmhostd` — um serviço em segundo plano (daemon): ele executa os modelos e monitora a memória das placas de vídeo. O `lhctl` — uma interface de console com modo de texto em tela cheia: por meio dele se gerencia a operação do aplicativo, os seus parâmetros e os motores, e também se criam os tokens de acesso à API.

Os modelos são computados diretamente pelo motor — um programa separado que o llmhost inicia e interrompe. Para os modelos de texto, é o [llama.cpp](https://github.com/ggml-org/llama.cpp) em builds oficiais, sem qualquer alteração; para imagens — o [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), que o aplicativo instala por conta própria com um único comando (`lhctl engine install sd`).

![Tela principal do lhctl: registro de modelos, estado das placas e dos artistas, barra de teclas](tui-main-0.8.0.png)

---

## Principais recursos

- **Interface única de acesso aos LLM.** O cliente é configurado contra o BaseURL `http://127.0.0.1:7330/v1`. O token de acesso — a chave da API — é criado e gerenciado na interface em tela cheia do `lhctl`. Qualquer modelo que você escolha, o BaseURL e o token permanecem os mesmos.
- **Vários modelos ao mesmo tempo.** Na memória de vídeo (VRAM) podem residir vários modelos de uma vez — por padrão, não mais que dois: por exemplo, um modelo de conversa e um modelo para busca em documentos. Cada requisição escolhe o modelo pelo nome. Se não houver espaço para um modelo novo, é descarregado aquele ao qual ninguém recorreu há mais tempo; a requisição seguinte a ele o carregará novamente.
- **Configurações com várias GPUs.** O modelo é posicionado na placa mais rápida em que couber inteiramente. Se, no momento do carregamento, houver pouca memória livre nessa placa, utiliza-se a seguinte, com espaço suficiente. Um modelo que não couber em nenhuma placa é distribuído por todas. Nos modelos MoE (mixture of experts — "mistura de especialistas"), quando falta espaço, os especialistas são posicionados na memória RAM.
- **Catálogo do Hugging Face com sugestões.** A busca de modelos pode ser feita diretamente do `lhctl` — pelo comando `search` ou no modo em tela cheia. Antes mesmo do download, já se vê se o modelo caberá nas suas placas e qual contexto ele receberá, isto é, quanto texto conseguirá considerar em uma única requisição. Para cada modelo, o catálogo sugere um quant — uma variante com pesos comprimidos até uma precisão menor. Antes de um download começar, é exibida uma estimativa — o tamanho final linha por linha, antes do primeiro byte baixado; se companheiros (um módulo MTP e uma projeção de visão) forem baixados junto com o modelo, o programa pergunta se eles são necessários, e a resposta n baixa apenas o arquivo do modelo. Um download interrompido continua do ponto onde parou, e um download em andamento pode ser interrompido a qualquer momento (`lhctl pull stop` ou `Ctrl-X` na interface): o arquivo parcialmente baixado é preservado e será completado na nova tentativa. A integridade do arquivo baixado é verificada pelo algoritmo SHA256.
- **Geração de imagens.** O segundo motor, o sd-server, é instalado com um único comando (`lhctl engine install sd`). Os modelos que desenham a partir de uma descrição em texto — no programa eles se chamam artistas — são baixados do catálogo embutido (`lhctl image pull z-image-turbo`) ou de qualquer repositório do Hugging Face cujos arquivos estejam organizados nas pastas convencionadas. Os três componentes do modelo (o modelo de difusão, o codificador de texto e o VAE) são distribuídos por suas categorias automaticamente, e o componente comum a vários artistas é baixado uma única vez. A geração e a edição por imagem de referência são realizadas pelas rotas compatíveis com a OpenAI `/v1/images/generations` e `/v1/images/edits`. O artista trabalha na própria placa (`image-gpu`) e divide a memória de vídeo com os modelos de linguagem, sem despejar os que estão ocupados. Detalhes na seção "Imagens: catálogo de artistas".
- **Escolha automática de parâmetros para o seu hardware.** Antes de executar um modelo, o próprio llmhost escolhe o tamanho do contexto, o grau de compressão do cache KV (o cache da atenção: ele guarda os resultados do processamento do texto já lido e cresce junto com o contexto) e o posicionamento de um modelo MoE grande entre as placas. A configuração automática, em regra, produz parâmetros ótimos. O modo de configuração manual é ativado pelo parâmetro `auto-params = false` — a partir daí, os demais parâmetros são definidos por meio do `lhctl`.
- **Decodificação especulativa.** A especulação acelera a geração: um modelo auxiliar, o rascunho, propõe vários tokens de uma vez à frente, e o modelo principal os verifica em uma única passagem. O módulo MTP nativo (multi-token prediction — "previsão de vários tokens") e as camadas nextn embutidas no modelo (Qwen3.6, GLM) são conectados sem configuração. Junto com o quant escolhido, o `lhctl pull` baixa o módulo MTP compatível e a projeção de visão (o módulo mmproj, que permite ao modelo de linguagem compreender imagens), se existirem no repositório; entre várias variantes de MTP, é escolhida a mesma classe de quantização do modelo principal. A especulação é ativada e desativada no cartão do modelo pela chave `mtp-mode = off/on/auto`.
- **Controle do raciocínio.** O modo de raciocínio (thinking) — as reflexões do modelo antes da resposta final — é definido individualmente para cada modelo pelo comando `lhctl thinking <modelo> auto|on|off` ou pela tecla T no cartão da interface em tela cheia. O modo é transmitido ao motor pela flag `--reasoning`; com o valor `auto`, o próprio motor decide pelo padrão da requisição.
- **Modo de precisão elevada precision-first.** Para o trabalho agêntico (programas que recorrem ao modelo em muitos passos seguidos), o modo é ativado com um único comando, `lhctl precision <modelo> on` (tecla P no cartão ou requisição `POST /v0/models/precision`). Nesse modo, o cache da atenção é guardado por força no formato completo f16 (um `cache-type` explícito do usuário prevalece), o raciocínio é ativado, o estouro de contexto devolve um erro 400 com explicação em vez da alteração imperceptível do histórico do diálogo, e o tempo de retenção do modelo na memória de vídeo dobra. O modo está ligado ao raciocínio de forma simétrica: ativar um ativa também o outro com a mesma gravação na configuração, e desativar o raciocínio desativa também o modo de precisão.
- **Checkpoints nomeados de estado.** O slot do modelo — o contexto de um diálogo junto com o cache calculado — pode ser salvo sob um nome e retomado a qualquer momento: `POST/GET/DELETE /v0/models/checkpoint` ou o cabeçalho `X-Llmhost-Restore: <nome>` na requisição. Sem o cabeçalho, a restauração ocorre automaticamente, pela coincidência do início do diálogo (o hash do prefixo das mensagens). O instantâneo não é consumido nem removido por conta própria — apenas por uma requisição explícita. O trabalho com documentos longos deixa de pagar o reprocessamento do prompt a cada retorno à conversa.
- **Autoajuste baseado em medições reais.** O planejador — a parte do daemon que calcula os parâmetros de carregamento — aprende com o tráfego real: as velocidades medidas são gravadas no perfil do modelo junto com o comprimento real do contexto, e na ociosidade o planejador experimenta por conta própria os tamanhos vizinhos do cache MoE e fica com o melhor. Uma variante que é mais rápida, porém responde pior, não é aceita: no mesmo período de ociosidade, o modelo cumpre pequenas tarefas de verificação (busca de um fato no contexto, trabalho com ferramentas, código), e as suas respostas são comparadas com as atuais; se um modelo verificador estiver designado, exige-se também a coincidência com as respostas dele. O progresso do ajuste é visível no cartão do modelo e em `/v0/metrics` (`llmhost_loop_*`).
- **Retenção da memória de vídeo.** Um modelo sem requisições é descarregado da memória de vídeo após 15 minutos de inatividade; o tempo de retenção é definido nas configurações. A primeira requisição ao modelo pela API o carrega de volta.
- **Métricas.** `/v0/metrics` fornece métricas no formato Prometheus: requisições, erros, tokens, velocidade de geração, memória das placas, além das leituras do próprio motor para cada modelo — as velocidades de decodificação (geração de tokens) e de prefill (processamento do prompt), a fração de rascunhos aceitos — tomadas dos processos em execução. Em forma de tabela e de gráfico, elas são exibidas pelo `lhctl metrics -w` e pela tela de métricas da interface em tela cheia (tecla `m`).
- **API fechado.** A API local exige um token de acesso pessoal — ao contrário de muitos aplicativos semelhantes. Um programa alheio no mesmo computador não poderá usar o modelo sem que você perceba. Isso foi feito para que os recursos da máquina sejam gastos apenas sob o seu controle.

---

## Instalação em um comando

O instalador baixa o arquivo estático do GitHub Releases; os executáveis não possuem dependências externas. **Root não é necessário e o sudo não é utilizado**: os executáveis são instalados em `~/.local/lib/llmhost`, o link simbólico `lhctl` — em `~/.local/bin`, o serviço é registrado como uma unidade **user** do systemd, os dados ficam em `~/.local/share/llmhost`. Tudo permanece no diretório home. O sistema deve ter `curl`, `tar`, `sha256sum` e systemd.

**A distribuição de referência é o Ubuntu.** O desenvolvimento e os testes são realizados no Ubuntu; em outras distribuições, o pleno funcionamento não é garantido — não houve testes.

```bash
curl -fsSL https://github.com/bkisonka/llmhost/releases/latest/download/install.sh | sh
```

O script perguntará o diretório para os modelos, propondo o caminho padrão, e gravará a resposta no arquivo de configuração `llmhost.conf`; o diretório pode ser definido sem pergunta, pela flag `--models-dir CAMINHO`. Em seguida, o script verificará a integridade do arquivo, instalará o `llmhostd`, o `lhctl` e o manifesto em `~/.local/lib/llmhost`, criará o link simbólico `lhctl` em `~/.local/bin` (esse diretório faz parte do `PATH`), registrará e iniciará o serviço systemd e instalará o motor — o llama.cpp. Se houver `nvidia-smi` no sistema, será escolhida a build para `cuda12`; caso contrário, a para `vulkan`.

Flags do instalador: `--version TAG` (um release específico em vez do mais recente), `--engine auto|BUILD|none` (o padrão `auto` pega o primeiro build cuda do manifesto quando há NVIDIA ativa, senão `vulkan`; valores explícitos: `cuda12`, `cuda13`, `vulkan` ou `none`), `--no-engine`, `--no-start` (não registrar o serviço systemd; se o daemon já estiver rodando manualmente, o motor ainda é instalado, caso contrário o instalador imprime o comando exato), `--models-dir CAMINHO`. Para espelhos e caminhos não padrão, existem as variáveis `LLMHOST_BASE_URL`, `LLMHOST_DIR`, `LLMHOST_BIN_DIR`, `LLMHOST_MODELS_DIR`, `LLMHOST_ALLOW_NO_SHA256=1` (instalação deliberada sem soma de verificação; por padrão a ausência dela é recusa). Detalhes: `install.sh --help`.

**De onde vem cada download.** O motor llama.cpp é baixado apenas dos releases oficiais (github.com/ggml-org/llama.cpp): os endereços e as somas de verificação SHA256 estão fixados no `manifest.json`, e a instalação é executada pelo próprio daemon. Os modelos são baixados do Hugging Face também com verificação SHA256. Não há outras fontes de rede. **Não é obrigatório baixar o llama.cpp por meio do aplicativo**: é possível baixar um release do llama.cpp na mesma página e descompactá-lo em `<diretório de dados>/engine/cuda12/` (para Vulkan — `engine/vulkan/`) — o daemon encontrará a build por conta própria, a busca percorre todas as subpastas, e o `lhctl engine` a exibirá como instalada. O instalador sabe dispensar o motor por completo (parâmetro `--no-engine`). Uma build de qualquer outro lugar é conectada pela chave `[general] llama-server` com o caminho, no `llmhost.conf`.

A **atualização** é feita pelo mesmo comando: o daemon é interrompido, os arquivos são substituídos e o serviço é iniciado novamente. Os dados, os modelos e as medições acumuladas permanecem. Se a porta de controle não for a padrão, execute `export LHCTL_PORT=PORTA` antes de atualizar. O próprio llama.cpp é atualizado à parte: `lhctl engine update`.

**Histórico de versões do motor.** Cada atualização da versão fixada do llama.cpp — por `lhctl engine update --reason "por quê"`, por uma tecla da interface ou pela API — acrescenta um registro ao arquivo `engine-history.json` no diretório de dados: data, versão anterior e nova, cliente e motivo. As atualizações são feitas em favor de novas arquiteturas de modelos, e o registro do «por quê» diz o que foi trocado e o que foi ganho quando surge a questão de reverter.

**Verificação do parque na nova versão.** A instalação de um release diferente do atual inicia uma verificação: os modelos listados na chave `pin-etalon-models` são carregados um a um enquanto o sistema está ocioso — cada modelo que carrega e gera confirma que o release não quebrou o parque. O resultado, com o motivo da falha, aparece no `lhctl status` (linha «Verificação») e no `lhctl engine`; uma falha «unknown model architecture» em um modelo novo significa que a arquitetura dela não existe no release atual e é preciso uma atualização mais recente do motor. O valor de tps no registro é referência: a verificação responde se o parque funciona nesta versão, sem bloquear nada. O conjunto é vazio por padrão (verificação desligada); a composição é a chave `pin-etalon-models` no `llmhost.conf`, ids de modelo separados por vírgula.

Todos os dados ficam em `~/.local/share/llmhost`. Se `$XDG_DATA_HOME` estiver definido, em `$XDG_DATA_HOME/llmhost`. A variável `LH_DATA_DIR` redefine esse local. Ali ficam o arquivo de configuração `llmhost.conf`, as chaves `token.txt` e `api_tokens.json`, o motor, os modelos e o log `log.txt`.

### Pacote no repositório Sisyphus do ALT Linux

Usuários do ALT Linux podem instalar o aplicativo a partir do Sisyphus, o repositório de pacotes contínuo dessa distribuição. O pacote é construído a partir dos mesmos códigos-fonte dos releases do GitHub; quem o constrói e mantém é um mantenedor de pacotes do ALT Linux, de modo que a versão do pacote pode ficar atrás do release mais recente. O pacote instala os executáveis `llmhostd` e `lhctl` em `/usr/bin`, o bash completion para o `lhctl` e o serviço como uma unidade **user** do systemd. Os motores llama.cpp e sd-server não fazem parte do pacote — o aplicativo os instala por conta própria (`lhctl engine install` e `lhctl engine install sd`).

A instalação usa as ferramentas de pacotes padrão do ALT Linux:

```bash
apt-get update && apt-get install llmhost
```

Após a instalação, é preciso habilitar e iniciar o serviço — o pacote não faz isso por si só:

```bash
systemctl --user daemon-reload
systemctl --user enable --now llmhostd
```

A atualização chega junto com as atualizações do sistema. O diretório de dados é o mesmo da instalação em um comando, `~/.local/share/llmhost`, portanto os modelos, as configurações e as medições acumuladas migram entre os dois métodos de instalação sem nenhuma ação da sua parte.

### Primeira execução do zero

```bash
lhctl status                  # o serviço já foi iniciado pelo instalador
lhctl pull qwen3              # modelo: o quant será escolhido para as suas placas
lhctl chat qwen3 "olá!"       # uma conversa
lhctl                         # interface em tela cheia (registro, catálogo, chat)
```

A interface web abre no navegador no endereço da Control API — `http://127.0.0.1:7331/`: as mesmas seções que na interface em tela cheia (modelos, motor, catálogo, chat, tokens, configurações). O token de acesso ela solicita uma única vez e o guarda no navegador.

---

## Compilação a partir do código-fonte e serviço systemd

```bash
cmake -S . -B build-linux && cmake --build build-linux -j$(nproc)
LH_LOG_STDERR=1 ./build-linux/llmhostd      # execução em primeiro plano
./build-linux/lhctl status                  # outro terminal
```

**Execução como serviço** (o modo principal): a unidade de usuário do systemd é instalada pelo script `scripts/install-systemd.sh`. Ele grava o `~/.config/systemd/user/llmhostd.service` e executa `enable --now`. Em seguida:

```bash
systemctl --user status llmhostd
systemctl --user restart llmhostd   # após alterar as portas no llmhost.conf
journalctl --user -u llmhostd -f    # log em tempo real
loginctl enable-linger              # iniciar o serviço na partida da máquina, sem login
```

Na unidade está definido `Restart=always`, por isso o daemon permanece constantemente sob o controle do serviço: até mesmo um encerramento correto (`lhctl quit`, SIGTERM) é tratado pelo systemd como falha, e após dois segundos ele é iniciado novamente. Interromper o daemon intencionalmente só é possível pelo comando `systemctl --user stop llmhostd`. Iniciar o executável manualmente, por meio de setsid ou nohup, não é recomendável: o processo sai do controle do serviço.

`KillMode=control-group` significa que a interrupção do serviço encerra tanto o daemon quanto todos os processos llama-server iniciados por ele. Se o daemon terminar de forma abrupta fora do systemd, os processos remanescentes são encerrados na sua próxima execução; no log, a isso correspondem as linhas `orphan:`.

O arquivo de release é montado pelo script `scripts/package_release.sh [versão]`: são executados a compilação estática e os testes unitários; em seguida, em `dist/` aparecem o arquivo `llmhost-<ver>-linux-x64.tar.gz`, o arquivo com a soma de verificação e os materiais para a página de release.

---

## lhctl: referência rápida

O `lhctl` é o cliente de console da Control API: ele usa a mesma chave e o mesmo diretório de dados que o daemon. Chamado sem argumentos, ele abre a interface em tela cheia.

```bash
lhctl                            interface em tela cheia: registro de modelos,
                                 memória das placas, catálogo, chat, tokens
lhctl status                     painel de instrumentos: ocupação da memória de
                                 vídeo por placa, modelos; -w — atualizar em tempo real
lhctl models [--raw]             registro de modelos; --raw — identificadores linha a linha
lhctl search qwen3               busca no catálogo do Hugging Face: tamanho, estimativa
                                 de VRAM, caberá nas suas placas (→ lhctl pull)
lhctl pull qwen3                 baixar o modelo pelo nome: o quant para a placa
                                 é escolhido sozinho (+mmproj e módulo MTP, se houver;
                                 antes do download é exibida a estimativa de tamanho)
lhctl pull stop                  interromper o download em andamento: o arquivo
                                 parcial fica no disco, e um novo pull o completa
lhctl chat qwen3                 diálogo no terminal (saída em fluxo, /bye — sair)
lhctl chat qwen3 "pergunta"      uma pergunta — uma resposta (para scripts)
lhctl bench                      medição dos builds do motor em um modelo
lhctl engine                     motor: versão fixada, builds, estados
lhctl engine update              release novo do llama.cpp: fixação da versão e instalação
lhctl engine install cuda12      (re)instalar o build da versão fixada
lhctl engine use cuda12          escolher explicitamente o build de execução (auto — pelo hardware)
lhctl load Qwen3-0.6B-Q8_0       carregar (nome do registro ou caminho de um .gguf)
lhctl show Qwen3-0.6B-Q8_0       cartão do modelo: arquitetura, quant, contexto
lhctl ctx qwen3 32768            contexto do modelo definido manualmente (auto — remover)
lhctl precision qwen3 on         modo de precisão elevada do modelo: KV f16 e thinking,
                                 erro 400 com explicação em vez da alteração
                                 imperceptível do histórico
lhctl set                        tabela de chaves [general] e gravação na configuração
lhctl tokens add rag2            token nomeado /v1 (rm — revogar)
lhctl rm Qwen3-0.6B-Q8_0         remover o modelo de forma irreversível (junto com os
                                 arquivos relacionados; pede confirmação,
                                 --yes — sem pergunta)
lhctl image                      geração de imagens: estado e catálogo de artistas
lhctl image pull z-image-turbo   baixar um artista (sem nome — lista dos embutidos;
                                 ou org/repo com recipes/ e arquivos por pastas)
lhctl image rm z-image-turbo     remover o artista do disco (o modelo carregado
                                 o daemon interrompe por conta própria;
                                 --yes — sem pergunta)
lhctl image load z-image-turbo   carregar o artista (unload — interromper);
                                 as requisições a ele vão pelas rotas /v1/images/*
                                 da porta OpenAI
lhctl unload [modelo]            descarregar um modelo (ou todos — sem nome);
                                 --force — por força para um ocupado: interrompe
                                 todas as gerações dele para todos os clientes
lhctl mtp qwen3 off              especulação do modelo: auto / on / off (como lhctl ctx)
lhctl thinking qwen3 off         raciocínio do modelo: auto / on / off
lhctl vision qwen3 off           modo vision: auto (projeção escolhida pelo nome) / off
lhctl cache-type qwen3 f16       classe do cache KV: auto (o planejador decide) / f16 / q8_0 / q4_0
lhctl metrics -w 2               métricas do motor por modelo (gráfico; sem -w —
                                 uma única leitura)
lhctl quit                       encerrar o daemon
```

**Interface em tela cheia.** As setas e PgUp/PgDn movem a seleção pela lista de modelos, os dados são atualizados uma vez por segundo e, ao sair, o terminal volta ao estado original. Principais teclas:

- `Enter` ou `F3` — cartão do modelo: arquitetura, quant, contexto; `C` define o contexto manualmente, `M` alterna o modo de especulação e, para um modelo carregado, o cartão mostra os argumentos de execução reais do motor.
- `F2` — estado detalhado dos modelos carregados: as camadas e seu posicionamento, o rascunho, o cache KV.
- `F4` — conversar com o modelo; `F5` — carregar o modelo selecionado; `F7` — catálogo do Hugging Face com busca e quants; `F6` — tokens de acesso; `F9` — motor com o andamento da instalação.
- `F8` — descarregar o modelo selecionado (se ele estiver ocupado com uma geração, a interface pedirá confirmação da interrupção forçada); `Ctrl-U` — descarregar todos.
- `i` — seção de imagens: artistas, seu carregamento, download e remoção; `m` — tela de métricas (velocidades de decodificação e de prefill, fração de rascunhos aceitos — em tabela e gráfico).
- `Ctrl-D` — remover o modelo do disco; `Ctrl-X` — interromper o download em andamento (a partir de qualquer tela).

**Autocompletar** (bash): adicione `source <(lhctl completion bash)` ao `~/.bashrc` — depois disso, `lhctl load <TAB>` exibirá os identificadores do registro.

**Determinação da chave e da porta.** O token é obtido do `token.txt` no diretório de dados (`~/.local/share/llmhost`). A porta de controle padrão é 7331. Ambos os valores são redefinidos pelas flags `--token` e `--port` ou pelas variáveis `LHCTL_TOKEN` e `LHCTL_PORT`. As respostas vão para o stdout, os erros, apenas para o stderr. Códigos de saída para scripts: **0** — sucesso, **1** — servidor inalcançável, **2** — token inválido (401), **3** — erro de requisição (404/500), **4** — erro de argumentos.

---

## Ciclo de vida do modelo: carregamento, retenção, descarga

- **O carregamento** leva segundos; o estado do modelo e a memória de vídeo ocupada são mostrados pelo `lhctl status` e pelo `/v0/status`.
- **Retenção da memória de vídeo.** Se não houver requisições ao modelo por mais de `unload-after-min` minutos (quinze por padrão), ele é descarregado automaticamente da memória de vídeo. Para o cliente, isso é imperceptível: a primeira requisição o carrega novamente, e a resposta chega com atraso de alguns segundos. Cada descarga é registrada no log.
- **O cancelamento da requisição pelo cliente interrompe a geração.** Se o cliente corta a conexão (cancela a tarefa no aplicativo, fecha a aba), o daemon percebe e encerra a geração que se tornou desnecessária: o modelo não gasta tempo com uma requisição abandonada, e o slot é liberado imediatamente. O evento é registrado no log e contabilizado na métrica `client_gone` (`GET /v0/metrics`).
- **A descarga manual** — `lhctl unload` ou a tecla `F8`: a memória é liberada imediatamente, e a escolha do modelo é preservada. Um modelo ocupado com geração não é descarregado sem uma decisão explícita — a requisição recebe uma recusa com explicação. A interrupção forçada (`lhctl unload <modelo> --force`; na interface em tela cheia — confirmação pela `F8`) corta todas as gerações dele para todos os clientes.
- Em caso de falta de memória ou de arquivo corrompido, surge uma entrada no log, e o modelo recebe a marca `failed` no registro. Se o modelo não couber inteiro, o planejador reduz automaticamente os parâmetros antes da execução e registra o que exatamente foi alterado.

---

## Atendimento simultâneo de vários modelos

O daemon mantém **vários modelos ao mesmo tempo** — tantos quantos define `models-max` (2 por padrão; `1` — manter um único modelo, `0` — sem limite) e tantos quantos couberem na memória de vídeo. Os parâmetros de cada modelo são calculados separadamente.

- **Carregamento do segundo modelo — ambos permanecem na memória.** Os estados são visíveis no `lhctl status` e no `lhctl models`.
- **Quando falta espaço, é descarregado o modelo inativo ao qual ninguém recorreu há mais tempo.** O evento é registrado no log. O modelo descarregado é carregado novamente pela requisição seguinte.
- **Escolha do modelo por cada requisição.** Em uma requisição OpenAI, é o campo `model`. A lista de nomes é retornada por `GET /v1/models` e `lhctl models --raw`. Se o campo estiver vazio, responde o último modelo carregado.
- **Requisições paralelas.** Um modelo pode atender vários clientes ao mesmo tempo. A chave `parallel` (1 por padrão) define o número de requisições simultâneas. O contexto do modelo é dividido igualmente entre elas, e o orçamento de memória é recalculado para que tudo caiba.
- **Modelos de embedding** (representações vetoriais de texto). Famílias como BERT (nomic-embed, bge, e5, gte) são reconhecidas pela arquitetura; as chamadas a elas são realizadas via `/v1/embeddings`. Elas não participam dos chats.

---

## Orquestração pelo daemon (harness)

O daemon opera no modo harness: as decisões sobre qual modelo carregar, em qual placa e quando são tomadas pelo daemon, não pelo motor. Para cada modelo na memória de vídeo é iniciado um processo llama-server **separado**, e o proxy embutido — o servidor que recebe as requisições dos clientes e as transmite aos processos do motor — distribui as requisições pelo campo `model`.

Essa escolha se deve ao fato de o roteador embutido do llama.cpp mudar de release para release, e cada atualização do motor exigiria verificar novamente o seu comportamento. No modo harness, o motor é substituído por uma versão nova sem alterar a lógica do daemon: os planos de posicionamento, a descarga dos modelos não ocupados, a especulação, o trabalho com imagens e o contexto manual permanecem como antes.

Regras para vários usuários:

- **O modelo ocupado não é descarregado.** Enquanto a geração está em execução, o modelo não é tocado, de onde quer que venha outra requisição. `lhctl unload` e `POST /v0/unload` para um modelo ocupado retornam uma recusa com explicação. A exceção é uma e explícita: `POST /v0/unload` com `"force": true` (ou `lhctl unload <modelo> --force`) descarrega o modelo por força, cortando todas as gerações dele para todos os clientes.
- **Quando falta espaço, apenas os modelos não ocupados são descarregados.** Se faltar memória para o modelo novo, o daemon descarrega os modelos inativos e carrega o novo.
- **Se a memória é retida por modelos ocupados, a requisição aguarda.** Ela entra na fila e é executada assim que um dos modelos terminar o trabalho e for descarregado. Se a espera exceder `queue-ttl` segundos (180 por padrão), o cliente recebe uma resposta 504 com explicação. O número de requisições que podem esperar um modelo é definido por `queue-depth` (16 por padrão). O estado da fila é refletido nas métricas `llmhost_queue_depth`, `llmhost_queue_wait_ms` e `llmhost_queue_timeouts_total` em `GET /v0/metrics`.
- **Após o reinício do daemon, os modelos são restaurados.** A lista dos modelos que estavam na memória de vídeo é salva no `state.json`.

Chaves: `queue-ttl` (valor zero — espera proibida: em caso de ocupação, recusa imediata com explicação) e `queue-depth`. Ambas são aplicadas sem reinício.

---

## Configurações com várias GPUs

O daemon identifica todas as placas de vídeo por meio da NVML (biblioteca de gerenciamento da NVIDIA) e posiciona os modelos automaticamente.

Como placa principal do modelo é designada a mais rápida em que ele couber inteiro. As placas são ordenadas por potência de computação: primeiro pela compute capability; em caso de empate, pelo volume de memória. As placas em que o modelo não couber inteiro são excluídas da consideração.

Se, no momento do carregamento, a placa escolhida não tiver memória livre suficiente, é utilizada a placa seguinte com volume suficiente. `main-gpu` e `tensor-split` definidos manualmente têm prioridade sobre essa escolha.

Um modelo que não couber em nenhuma placa é distribuído por todas as placas de uma vez. Um modelo denso (não MoE) que exceda o **volume total da memória de vídeo de todas as placas** opera em modo híbrido: as camadas são distribuídas pelas placas proporcionalmente à memória delas, e a parte que não couber permanece na memória RAM. Nos modelos MoE, os especialistas são transferidos para a memória RAM. Se, segundo o cálculo, faltar espaço a um modelo pesado, os modelos inativos são descarregados automaticamente.

- A capacidade de acomodação é avaliada para a placa escolhida para o modelo. A memória de cada placa é mostrada pelo `lhctl status` e pelo `GET /v0/status` (o array `gpus`); o `lhctl models` indica a placa de cada modelo, e o valor −1 significa distribuição por todas as placas.
- A fixação à placa é definida pela chave `main-gpu` na seção do modelo no `llmhost.conf`. É uma preferência, não uma ordem: se o modelo não couber inteiro na placa indicada, mas couber em outra, o daemon o transferirá e gravará no log: «пин карты N не вмещает модель целиком — целиком на карту M» ("a versão fixada da placa N não acomoda o modelo inteiro — inteiro na placa M").
- O `tensor-split` define as frações das placas explicitamente e é executado exatamente como indicado. Pela mesma chave se define o posicionamento parcial de camadas na memória RAM com uma placa de volume pequeno, por exemplo `main-gpu = 0` e `tensor-split = 1,0`. Quando a velocidade de geração é limitada pelo processador, a especulação traz o maior ganho (ver a seção "Sobrescrita de parâmetros por modelo").
- Dois modelos podem ser fixados à mesma placa. Eles só poderão operar ao mesmo tempo se ambos couberem; caso contrário, o primeiro permanece na memória de vídeo, e o segundo recebe a marca `failed`. Nesse caso, não ocorre descarga automática do primeiro.
- O motor é iniciado com a variável `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Sem ela, a CUDA numera as placas por velocidade, e a fixação por número pode acabar em outra placa.

Em uma configuração de teste com duas placas (uma 3060 de 12 GiB e uma RTX PRO 4000 Blackwell de 24 GiB, medição de 02.10.2026), a Qwen3.8-27B Q4_K_XL em modo repartido mostrava 23 tok/s; com o módulo MTP nativo, 36 tok/s. Uma MoE 30B-A3B com especialistas na memória RAM, 26 tok/s. O catálogo avalia a acomodação pelo volume total de todas as placas.

---

## Adição e remoção de modelos

O catálogo de modelos é uma pasta comum no disco (`models-dir`); o llmhost monitora o seu conteúdo por conta própria.

- **Colocação de um arquivo `.gguf` no catálogo** (download manual ou cópia de outro computador): em poucos segundos, o modelo aparece no registro e na lista da API. Reinício não é necessário, e os modelos carregados não são tocados. Um grupo de arquivos llama.cpp do tipo `…-00001-of-00004.gguf` é um único modelo, não uma entrada para cada parte.
- **Remoção manual do arquivo** — o modelo desaparece do registro da mesma forma.
- **`lhctl rm`** (ou `Ctrl-D` na interface em tela cheia) remove o modelo junto com os arquivos relacionados: a projeção de visão, o módulo MTP e todas as partes do grupo. Não há lixeira: a remoção é executada imediatamente e de forma irreversível. O comando pede confirmação; a flag `--yes` desativa até ela. O modelo carregado é descarregado automaticamente antes da remoção.

---

## Imagens: catálogo de artistas

![A tela "Imagens": artistas com seus tamanhos e receitas de geração; a tecla I instala ou atualiza o motor](tui-images-0.7.0.png)

As imagens são geradas pelo segundo motor, o sd-server, com o seu próprio catálogo de modelos: `diffusion_models/`, `text_encoders/`, `vae/`, receitas `recipes/*.json` e vínculos `llmhost-image.json`. Ele não vem na distribuição — o aplicativo o instala por conta própria. O comando **`lhctl engine install sd`** baixa o arquivo pronto (o executável, o conjunto de receitas e a licença do projeto original), verifica a soma de verificação SHA256, descompacta em `engine/sd/`, ao lado dos motores llama.cpp, e memoriza a versão instalada. Enquanto o motor não estiver instalado, a tentativa de gerar uma imagem ou de baixar um artista termina com uma mensagem compreensível que traz o comando de instalação; na interface em tela cheia, a mesma instalação é iniciada pela tecla `I` na tela de imagens. O arquivo pronto está compilado para CUDA (placas Ampere e mais recentes, via PTX) e apenas para Linux; a atualização é executar o mesmo comando novamente, e o artista carregado deve ser descarregado durante a instalação. O download de artistas usa o mesmo mecanismo do download de modelos de linguagem:

- **`lhctl image pull <nome>`** — baixar um artista do catálogo embutido (sem nome — mostrar a lista). As entradas do catálogo apontam para arquivos concretos em repositórios existentes do Hugging Face: os modelos de difusão e os codificadores quantizados vêm do unsloth, os VAE — dos repositórios Comfy-Org. A soma de verificação SHA256 é verificada, e o download interrompido continua. Os arquivos são distribuídos pelas pastas, e o vínculo e a receita são gravados automaticamente — o modelo aparece imediatamente no `lhctl image` e na lista `/v1/images/models`.
- **Fonte própria** — um repositório `org/repo` cujos arquivos estão organizados nas pastas convencionadas: exatamente um `recipes/*.json` (formato do sd-server) e um arquivo em cada um de `diffusion_models/` (`.gguf`), `text_encoders/` (`.gguf`) e `vae/`.
- **`lhctl image rm <nome>`** — remover o artista do disco: os arquivos de todos os seus componentes, a receita, se ela não for mais necessária a ninguém, e a entrada do vínculo. O modelo carregado é interrompido pelo próprio daemon. A confirmação é solicitada; `--yes` a desativa.

A edição por imagem de referência (`/v1/images/edits`) está disponível apenas para os modelos cuja receita lista a função `ref_images` no campo `features`. O mesmo campo é lido pelo próprio motor: o que não estiver nele é considerado não suportado. Uma requisição a um modelo sem essa função recebe a resposta `400` com explicação, e o motor nem chega a ser iniciado para isso. Há uma segunda condição: se a receita do modelo declara o slot `llm_vision` (o projetor de visão, exigido pelo motor quando o codificador de texto é um arquivo GGUF separado, como no qwen-image-2.1), esse projetor deve estar baixado. O `lhctl image pull <nome>` o baixa e o acrescenta ao vínculo; até lá, a requisição de edição também recebe `400` com explicação, sem iniciar o motor. A prontidão do modelo para edição é visível no `lhctl image` (o marcador "edição").

Na lista de modelos (`GET /v1/models`), os artistas aparecem com o prefixo `img-` no identificador e com os campos `owned_by: llmhost` e `kind: image` — assim o cliente os distingue dos modelos de linguagem. No campo `model` da requisição pode-se escrever tanto `img-<id>` quanto apenas `<id>`: o prefixo é opcional. Se o campo estiver vazio e a chave `image-model` estiver definida, o artista indicado nela é carregado automaticamente. O artista trabalha na própria placa (`image-gpu`; para um artista específico, a placa pode ser definida pela chave `main-gpu` na sua seção `<id>`) e divide a memória de vídeo com os modelos de linguagem pelas regras gerais: o que está ocupado com geração nunca é descarregado.

---

## Sobrescrita de parâmetros por modelo

A escolha automática, na maioria dos casos, produz o resultado ótimo. Se forem necessários valores individuais, cria-se, no mesmo `llmhost.conf`, uma seção para o modelo. O título da seção é o nome do arquivo sem `.gguf`. As alterações são aplicadas em poucos segundos; reinício não é necessário:

```ini
[Qwen3.8-27B-UD-Q4_K_XL]
main-gpu = 1
cache-type = q8_0
ctx-size = 65536
system = Você é o assistente de plantão. Responda de forma breve.
```

Comentário é uma linha inteira que começa com `#` ou `;`. O antigo `model_overrides.json` é lido somente se o `llmhost.conf` estiver ausente.

| Chave | Significado |
|------|-------|
| `ctx-size` | tamanho do contexto do modelo (dividido igualmente entre as requisições simultâneas `parallel`) |
| `n-gpu-layers` | quantas camadas posicionar na GPU (0 — como o planejador calculou) |
| `main-gpu` | número da placa para posicionamento (0, 1, …); −1 ou vazio — escolha automática |
| `tensor-split` | frações das placas na distribuição; por exemplo `0,1` — tudo na placa 1 |
| `cache-type` | cache KV: `f16` / `q8_0` / `q4_0`. Sem valor, a classe é escolhida pelo planejador: q8_0 quando o cache f16 sem compressão não alcança o teto de treino do modelo. Um valor manual prevalece sobre o modo de alta precisão e sobre as disposições (a divisão densa de camadas e a colocação parcial de especialistas dimensionam o cache por ele); comando `lhctl cache-type` |
| `mtp-mode` | especulação deste modelo: `on` e `off` ativam e desativam de forma inequívoca — independentemente do controlador de aceitação de rascunhos e da existência de módulo MTP; `auto` — decide a chave geral `mtp-mode` do `[general]` (a sobrescrita é descartada) |
| `system` | prompt de sistema para as requisições que não o trazem |
| `model-draft` | rascunho para a especulação (identificador, nome ou caminho) |
| `spec-type` | tipo de especulação: `draft-simple` (por padrão), `draft-mtp`, `eagle3`, `ngram-*` |
| `draft-n-max` | profundidade do rascunho deste modelo — quantos rascunhos o motor propõe por passo de geração (`0`–`64`). Um valor definido manualmente é passado ao motor como está e desativa a seleção automática para este modelo; sem valor — vale a seleção automática (ver "Seleção da profundidade do rascunho"). Comando `lhctl draft-n-max`, tecla N no cartão |
| `draft-card` | `spare` — posicionar o rascunho de arquivo `draft-simple` na placa reserva. O objetivo é liberar a memória de vídeo do modelo principal; a velocidade do rascunho em uma placa mais fraca costuma ser menor. Não se aplica ao rascunho MTP: ele deve permanecer na placa do modelo principal (o grafo de cálculo do cache KV é comum aos dois), e a transferência compromete o carregamento |
| `expert-card` | `spare` — posicionar parte dos blocos de especialistas MoE na placa reserva, quando os especialistas estão inteiramente no processador (`exps=CPU`); não atua sobre o posicionamento parcial (`n-cpu-moe`) |
| `moe-cache-mib` | tamanho do cache dos especialistas MoE quentes **deste** modelo. Três valores — três decisões: `N` — definir o tamanho em MiB exatamente para este modelo; `0` — proibir o cache para ele (o planejador posiciona os especialistas estaticamente); `-1` — voltar à chave geral `moe-cache-mib` do `[general]` (lá `0` — desligado, `N` — para todos, `-1` — escolha automática), isto é, remover a chave da seção. Uma proibição explícita e a ausência de decisão própria são coisas diferentes: os modelos têm ótimos diferentes, em contexto longo o cache pode não compensar, e com conjuntos pequenos de especialistas frequentemente usados — ao contrário |
| `thinking-mode` | modo de raciocínio deste modelo: `auto` — o motor determina pelo padrão da requisição, `on`/`off` — ativa ou desativa por força (flag `--reasoning`); comando `lhctl thinking`, tecla T no cartão |
| `vision-mode` | trabalho com imagens para este modelo: `auto` — a projeção de visão mmproj é conectada se o nome dela corresponde ao nome do modelo, `off` — o modelo opera sem projeção; comando `lhctl vision`, tecla V |
| `precision-first` | modo de precisão elevada para este modelo: `on` — cache KV em f16 por força (um `cache-type` explícito prevalece), raciocínio ativado, estouro de contexto — resposta 400 com explicação em vez da alteração imperceptível do histórico, tempo de retenção dobrado; `off` — modo comum. Comando `lhctl precision`, tecla P; a ligação com `thinking-mode` está descrita na seção "Principais recursos" |
| `ubatch` | o tamanho do pacote físico (ubatch) deste modelo: `128`–`16384`; sem valor — vale a chave comum `ubatch` de `[general]`. O buffer de cálculo escala com o tamanho do pacote, e em modelos híbridos com contexto longo isso pesa: num contexto de cerca de um milhão de tokens, reduzir o pacote de 2048 para 512 libera cerca de 15 GiB de memória de vídeo (medido num modelo de atenção esparsa) — é assim que um contexto de um milhão cabe numa placa de 24 GiB, com o valor 512. O valor também chega ao planejador: o plano de memória é calculado para o mesmo pacote com que o modelo vai rodar. Um valor acima de 2048 eleva junto o pacote lógico do motor; caso contrário o motor limita o pacote físico ao lógico (2048). Se o valor não estiver definido nem aqui nem em `[general]`, o motor roda com pacote de 512 enquanto o planejador reserva o buffer como para 2048, por isso para contextos longos o valor é definido explicitamente |

**Especulação.** Nos modelos com MTP embutido (Qwen3.6/3.5, GLM-4.5 e similares), a aceleração é ativada sem qualquer chave: o marcador `nextn_predict_layers` é lido do arquivo GGUF, e a especulação opera no modo `draft-mtp`.

Se o repositório do modelo no Hugging Face tiver um módulo MTP nativo (a subpasta `MTP/`), o `lhctl pull` baixará o arquivo compatível com o quant junto com o modelo, e no carregamento ele será conectado por conta própria. Se o módulo não couber, o carregamento se repetirá sem especulação. O interruptor é `mtp-mode = off` no `[general]`. Um par incompatível não é carregado e informa o motivo.

**Seleção da profundidade do rascunho.** Um modelo com rascunho MTP recebe, no carregamento, o valor da chave `--spec-draft-n-max` do motor — quantos rascunhos são propostos por passo de geração. O padrão do motor é 3, e está longe de ser o ótimo: na medição de 05.12.2026 (motor b12974, placa de 24 GiB), o modelo gemma-4-12b entregou 124 tok/s na profundidade 3 e 374 tok/s na profundidade 24 (×3,0), e o Qwen3.8-27B entregou 94 tok/s na profundidade 3 e 174 tok/s na profundidade 12 (×1,9). O valor é selecionado automaticamente: o modelo roda na profundidade inicial 12 de `[general] draft-n-max`, as leituras dessa profundidade são tiradas dos contadores do modelo em execução (tokens por passo de decodificação e tempo do passo), e as demais profundidades são tentadas uma por janela de ociosidade. A decisão é tomada por tokens por milissegundo de passo, e não pela fração de rascunhos aceitos — essa fração é sempre maior numa profundidade pequena. A profundidade encontrada é guardada no perfil do modelo, aplicada nos carregamentos seguintes e sobrevive ao reinício do daemon; uma mudança da versão do motor recomeça a seleção. Um valor manual é definido pelo comando `lhctl draft-n-max <modelo> auto|0…64` ou pela tecla N no cartão da interface em tela cheia e desativa a seleção para este modelo; a chave `draft-n-max` do `[general]` com valor `0` a desativa para todos os modelos.

O rascunho pode ser um módulo MTP, um modelo mais leve da mesma família ou um modelo definido manualmente. O rascunho é sempre posicionado na placa de vídeo **inteiro**, incluindo a camada de saída, e não depende de quantas camadas do modelo principal couberam na GPU.

Isso é relevante no posicionamento parcial do modelo. Medição de 06.10: um modelo 27B em uma placa de 12 GiB (24 camadas de 65 na GPU, geração limitada pelo processador) mostrava 3,6 tok/s sem especulação e 8,3 tok/s com módulo MTP (×2,3). Uma MoE 30B com especialistas na memória RAM e o par definido manualmente `model-draft = Qwen3-0.6B-Q8_0` acelerou de 29,8 para 37,2 tok/s (×1,25). Se não houver MTP nativo, serve um rascunho da mesma família com tokenizador comum, definido pelas chaves `model-draft` e `spec-type = draft-simple`.

**Controlador de aceitação de rascunhos.** A fração de tokens de rascunho aceitos varia de requisição para requisição — até em um mesmo modelo ela fica entre 0,64 e 0,98. Em uma requisição desfavorável, a especulação pode acabar mais lenta que a geração comum.

O daemon lê as estatísticas do log do processo do motor; a janela de observação é contada pelos contadores accepted e generated. Se a aceitação ficar consistentemente abaixo de `draft-accept-floor` por três janelas seguidas, e cada janela reunir pelo menos `draft-accept-min-tokens` tokens de rascunho, o rascunho automático é desativado, e o modelo é reiniciado sem especulação — até o próximo reinício do daemon. A decisão é tomada apenas na ociosidade e apenas quando há um único modelo na memória de vídeo. Um `model-draft` definido manualmente não é desativado — um aviso é gravado no log.

A exceção é a Qwen3.8-Flash-Next: em texto real, o seu módulo MTP nativo dá estavelmente uma fração de aceitação de 0.32–0.41 em todas as cinco variantes de conversão do modelo verificadas (o quant e a origem do módulo não influenciam isso). O controlador desativa esse rascunho por conta própria, e o modelo opera mais rápido sem especulação.

---

## Adaptação do planejador e reserva de VRAM

O cálculo da acomodação por fórmulas dá apenas uma aproximação: o erro chega a um gigabyte devido aos buffers de trabalho MoE, às arquiteturas híbridas e ao formato NVFP4. Por isso, o daemon **refina o cálculo pelas cargas reais**.

Após cada carregamento bem-sucedido, ele mede pela NVML quanta memória de vídeo o modelo ocupou de fato e grava em `model_profiles.json` a diferença entre o real e a soma dos pesos com o cache KV. Um registro separado é mantido para cada forma de execução: se a camada de saída está na placa ou na memória RAM, o tipo de cache, o tamanho do ubatch, a classe do motor, se os especialistas foram transferidos para a memória RAM, quantas camadas foram distribuídas. O registro é escalado para outro tamanho de contexto, e o carregamento seguinte já é planejado com base nele.

Se o cálculo recusa à camada de saída o lugar na placa, o daemon ainda assim tenta carregar o modelo com ela. Quando a memória realmente não basta, o modelo é reiniciado sem ela na placa, e a falha é memorizada. No log, a esses eventos correspondem as linhas `profiles:`. O arquivo com perfis pode ser removido — então o planejador começará o acúmulo novamente.

Em formas cuja medição ainda não foi tirada, o overhead de memória pode ser nomeado pelo **corretor de planos** — um modelo linear treinado sobre os pares "previsto/real" desta máquina. A política é definida pela chave `planner` no `[general]` e aplicada sem reinício: `heuristic` — apenas o cálculo analítico, enquanto os pares se acumulam (o padrão); `hybrid` — o corretor responde em cada plano sem medição; `auto` — o daemon conduz o ciclo do corretor por conta própria: acumula pares, treina o modelo quando há suficientes (pelo menos 30 carregamentos da versão atual do motor e pelo menos 8 formas distintas), verifica-o em carregamentos reservados e o habilita, e o desliga novamente quando a precisão degrada em carregamentos novos, até a troca da versão do motor.

A previsão do corretor é aplicada apenas dentro de limites confiáveis: não além de ±3 GiB do cálculo analítico e dentro da faixa de 64 MiB…8 GiB; um perfil medido prevalece sobre o corretor. Os pares são gravados em `planner_pairs.json` com qualquer valor da chave, o modelo do corretor em `planner.model`, a fase do ciclo em `planner_auto.json`; a política e a fase são visíveis em `/v0/status` (bloco `planner`).

Ao planejar, o daemon sempre deixa na placa uma **reserva de 1,5 GiB**. A própria verificação de acomodação do llama.cpp é desativada pela flag `-fit off`, e a reserva a substitui. A reserva cobre a inicialização dos contextos CUDA nas placas vizinhas (a biblioteca inicializa cada placa visível, e em uma quase cheia isso torna a execução não confiável) e os picos de consumo no processamento de imagens. No cálculo entra toda a carga sobre a placa: a projeção de visão e o rascunho são posicionados nela junto com os pesos.

O volume dos especialistas MoE é lido com exatidão: da lista de tensores do GGUF são somados os tensores com «exps» no nome, em vez de se tomar uma porcentagem do arquivo. Dessa soma dependem tanto a verificação de "se a memória RAM basta" quanto o orçamento da parte do modelo que permanece na placa.

Para o posicionamento parcial dos especialistas, a lista é lida por blocos: em parte das famílias, os primeiros blocos não contêm especialistas, e a divisão "igualmente por camada" superestimaria o volume da transferência. A transferência é realizada pela flag nativa do motor `--n-cpu-moe`.

As formas "especialistas na memória RAM", o posicionamento parcial de especialistas e a distribuição parcial de modelos densos também são perfilados. A memória ocupada por eles consiste de duas partes: a de vídeo vem da medição, e a de RAM, do tamanho do arquivo conhecido de antemão.

---

## Ajuste automático de parâmetros

A função está ativada por padrão (`auto-params = true`). Antes de executar cada modelo, o llmhost realiza o seguinte.

- Escolhe o **contexto** o maior possível para esse modelo e para as suas placas, e não um mínimo fixo: nos modelos modernos, são dezenas de milhares de tokens. As janelas SWA são lidas dos metadados do GGUF: na gemma-4, as camadas locais não reduzem o contexto das globais.
- **Comprime o cache KV** para `q8_0`, mas somente se o cache não comprimido não permitir acomodar um contexto razoável. Nos modelos pequenos, a compressão reduziria a velocidade em alguns por cento sem benefício. Se o contexto estiver definido manualmente (`ctx-size`) e o cache não comprimido couber nele, a compressão não é ativada: em f16, a decodificação é mais rápida e a qualidade, maior.
- Para **modelos MoE com memória limitada**, primeiro verifica o posicionamento parcial dos especialistas: os primeiros blocos são transferidos para a memória RAM, e os demais permanecem na placa. Cada bloco mantido na placa economiza a troca com a memória RAM em cada token. Se a variante não couber ou a memória RAM for insuficiente, os especialistas são transferidos inteiramente.
- **Considera de onde o modelo é lido.** Do disco local, o arquivo é lido de forma lazy, conforme a necessidade. Se o modelo estiver em um disco de rede, o llmhost, após o início, lê o arquivo sequencialmente para o cache de páginas uma única vez: caso contrário, nos primeiros minutos a geração seria interrompida nas páginas frias.

Cada escolha é visível no `/v0/status` (bloco `auto`) e no log. Se a automação não for desejada, defina `auto-params = false`: o plano é construído sem os degraus automáticos (compressão do KV, especialistas na memória RAM, aquecimento), e o número de camadas na GPU vem do `ngl`. O valor de `ctx` no `[general]` é o **limite inferior do plano**, e não uma definição exata: o planejador não reduzirá o contexto abaixo desse valor, mas também não cortará um modelo que caiba no seu máximo (na prática, `ctx = 8192` com `auto-params = false` produz os mesmos 40960 para o qwen3-0.6B). Definir o contexto com exatidão é possível para um modelo específico pelo comando `lhctl ctx <modelo> <n>` (a chave `ctx-size` na sua seção): o valor define o orçamento do planejador e funciona como o mesmo limite inferior; limitar o modelo por cima com ele não é possível.

Os dados de memória de vídeo nas placas NVIDIA vêm da NVML; a VRAM livre coincide com o `nvidia-smi` dentro da margem de erro da telemetria.

---

## Conexão de aplicativos clientes

Um aplicativo com suporte à OpenAI API requer três parâmetros.

> **O contrato completo da API** — portas, chave, endpoints, forma dos erros e garantias de compatibilidade — está em [API.md](API.md). A verificação rápida do contrato em um servidor em execução: `python3 tests/api_e2e.py --quick`. A comparação com o Ollama — [vs-ollama.md](vs-ollama.md). As medições são reproduzidas pelo script `bench_vs_ollama_linux.py`.

- **Endereço (base URL):** `http://127.0.0.1:7330/v1`
- **Chave da API:** o conteúdo do `token.txt` no diretório de dados. A mesma chave é exibida por `GET http://127.0.0.1:7331/v0/credentials`.
- **Nome do modelo:** um nome concreto de `GET /v1/models`, por exemplo `Qwen3-0.6B-Q8_0`. Se não for informado, responde o último carregado.

Verificação pela linha de comando:

```bash
TOKEN=$(cat ~/.local/share/llmhost/token.txt)
curl http://127.0.0.1:7330/v1/chat/completions -H "Authorization: Bearer $TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"model":"any","messages":[{"role":"user","content":"Olá!"}]}'
```

As mesmas operações via `lhctl` — o token e a porta são determinados automaticamente:

```bash
lhctl status
lhctl models --raw
lhctl load Qwen3-0.6B-Q8_0
```

Para scripts, há a Control API na porta `7331`, a chave é a mesma. O estado — `/v0/status`, a lista de modelos — `/v0/models`, o carregamento e a descarga — `/v0/load` e `/v0/unload`, o catálogo e o download — `/v0/catalog/search`, `/v0/catalog/model`, `/v0/pull` (início, estado e parada — `DELETE`), a medição dos motores — `/v0/bench`, a chave — `/v0/credentials`, as métricas — `/v0/metrics`, o encerramento — `/v0/quit`.

Repositórios privados do Hugging Face: coloque o seu token na variável `HF_TOKEN` antes de iniciar o daemon.

**Segurança.** Por padrão, ambas as APIs escutam em `127.0.0.1` e exigem chave Bearer. O arquivo `token.txt` é criado automaticamente, com permissões 0600 e chave criptograficamente aleatória. Aos clientes de navegador, o CORS é permitido apenas de `localhost` e `127.0.0.1`. Um frontend externo é adicionado em `cors-origins`.

**Serviço na rede local:** `openai-bind = 0.0.0.0` e `openai-port = 5050` no `[general]`. A porta OpenAI escuta todas as interfaces. A chave Bearer passa a ser obrigatória: não existe API aberto sem chave. A Control API permanece sempre no localhost.

---

## Configurações: llmhost.conf

O arquivo de configuração único é o `llmhost.conf` no diretório de dados, formato INI. A seção `[general]` contém as configurações gerais; as demais seções são as sobrescritas por modelo (descritas acima). O arquivo é editado manualmente, por meio do `lhctl set` ou pela API (`GET` e `POST /v0/settings`). Os comandos `lhctl ctx`, `lhctl engine use` e `lhctl engine update` também gravam aqui os seus valores.

A maioria das chaves é aplicada **sem reinício**: o daemon monitora o arquivo e, em poucos segundos, reinicia suavemente os processos do motor com os valores novos. As portas, `openai-bind`, `openai-auth` e `cors-origins` só entram em vigor após `systemctl --user restart llmhostd`.

```ini
[general]
models-dir = /data/models
ctx = 4096
```

As principais chaves do `[general]`. A tabela completa — `lhctl set` e [CLI-linux.md](CLI-linux.md), seção 6.

| Chave | Padrão | Significado |
|------|-----------|-------|
| `openai-port` | 7330 | porta do proxy OpenAI (reinício) |
| `control-port` | 7331 | porta da Control API e do lhctl (reinício) |
| `openai-bind` | 127.0.0.1 | `"0.0.0.0"` — acesso pela rede local; a chave Bearer torna-se obrigatória (reinício) |
| `openai-auth` | true | exigir chave Bearer na porta 7330 (reinício) |
| `cors-origins` | — | origens confiáveis (Origin) para CORS, separadas por vírgula (reinício) |
| `queue-ttl` | 180 | quantos segundos esperar na fila; 0 — não esperar |
| `queue-depth` | 16 | número máximo de requisições esperando um modelo |
| `models-max` | 2 | quantos modelos manter na memória de vídeo (0 — sem limite; os excedentes são descarregados — primeiro aqueles sem acesso há mais tempo) |
| `parallel` | 1 | número de requisições simultâneas por modelo (o contexto é dividido entre elas) |
| `auto-params` | true | escolha automática: o maior contexto possível, KV q8_0, distribuição entre as placas |
| `ctx` / `ngl` | 4096 / 999 | contexto e número de camadas na GPU definidos manualmente (com `auto-params = false`) |
| `ubatch` | 0 | tamanho do pacote físico (ubatch) do llama-server; 0 — o valor padrão do motor |
| `unload-after-min` | 15 | minutos de inatividade até a descarga; 0 — nunca |
| `gpu-pin` | true | posicionar o modelo na placa mais rápida em que ele couber inteiro; se lá houver pouca memória livre — na seguinte |
| `auto-draft` / `mtp-mode` | true / auto | especulação: um modelo mais leve da mesma família ou o módulo MTP (`auto\|on\|off`) |
| `draft-accept-floor` | 0.5 | se a fração de tokens de rascunho aceitos ficar três janelas seguidas abaixo deste limiar, o rascunho automático é desativado e o modelo é reiniciado sem ele; 0 — desativar o controlador |
| `draft-accept-min-tokens` | 1000 | a janela em que o rascunho propôs menos que este número de tokens não é contada pelo controlador |
| `draft-n-max` | 12 | a profundidade inicial do rascunho MTP até que a seleção automática reúna suas leituras (ver "Seleção da profundidade do rascunho"): o padrão do motor é 3 rascunhos por passo, e nos modelos medidos a profundidade encontrada vence por ×1,9–3,0. A profundidade encontrada pela seleção automática prevalece sobre esta chave; `0` — não passar a flag ao motor e desativar a seleção. Um valor manual na seção do modelo prevalece sobre tudo |
| `models-dir` | `<data>/models` | diretório de modelos GGUF |
| `engine-build` | — | build do motor (`cuda12`, `cuda13` ou `vulkan`); vazio — escolhido pelo hardware |
| `engine-release` | — | versão fixada do motor (`b13411` no manifesto fornecido); gravada pelo comando `lhctl engine update` |
| `llama-server` | — | caminho para o llama-server; vazio — é usado o motor instalado |
| `moe-cache-mib` | 0 | tamanho do cache dos especialistas MoE quentes na memória de vídeo: `0` — desligado, `N` — tamanho em MiB, `-1` — o planejador escolhe por conta própria. O tamanho entra no plano: um modelo apertado receberá menos, sem transbordo de memória |
| `planner` | heuristic | a política do corretor de planos — refinamento do overhead de memória em formas sem medição (detalhes em "Adaptação do planejador e reserva de VRAM"): `heuristic` — o cálculo analítico, enquanto pares "previsto/real" se acumulam; `hybrid` — o corretor responde em cada plano desse tipo; `auto` — o daemon habilita o corretor por conta própria quando há pares suficientes e o desliga quando a precisão degrada; aplicado sem reinício |
| `quality-verifier` | — | modelo verificador: ele cumpre as mesmas tarefas de verificação que o modelo verificado, e as respostas dele devem coincidir com as respostas do verificado; a divergência é sinal de erro de raciocínio. Vazio — a qualidade é considerada "não medida" |
| `extra-args` | — | flags adicionais de cada processo llama-server, separadas por espaço, exatamente como escritas (para builds experimentais e flags que ainda não existem no lançamento estável); o sentido das flags é definido pelo motor ao qual elas são transmitidas |
| `lang` | auto | idioma da interface: `auto` — pela localidade da máquina (russa → russo, qualquer outra → inglês), `ru`/`en` — por força; aplicado sem reinício (a interface `lhctl` e as respostas do daemon ao cliente) |
| `image-gpu` | 0 | placa do motor de imagens; para um artista específico, é possível definir a própria pela chave `main-gpu` na sua seção `<id>` — ela prevalece sobre a geral |
| `image-model` | — | artista carregado automaticamente em uma requisição `/v1/images/*` sem o campo `model`; vazio — apenas carregamento manual |
| `image-idle-min` | 15 | minutos de inatividade até a interrupção do motor de imagens; 0 — nunca |
| `image-models-dir` / `image-engine` / `image-extra-args` | — | diretório de modelos de imagens / caminho para o sd-server (vazio — `engine/sd/`) / flags adicionais do sd-server exatamente como escritas |

### Reversão de um motor experimental

Se um modelo opera com um build de motor de terceiros (a chave `llama-server` aponta para ele, e o `extra-args` define as flags dele) e algo deu errado, o retorno ao lançamento padrão leva segundos e não exige reinstalação:

```ini
[general]
llama-server =
moe-cache-mib = 0
extra-args =
```

O daemon aplicará as chaves sem reinício, e a requisição seguinte ao modelo o carregará no motor do release instalado. O build de terceiros reside em um diretório separado e não atrapalha o `lhctl engine update`; quando o motor padrão for atualizado e receber os recursos necessários, o build de terceiros e as flags adicionais podem ser simplesmente removidos.

O estado de operação (`last_model`, `mtp_choices`) é armazenado separadamente, no `state.json`, e não na configuração. As configurações do antigo `config.json` são migradas automaticamente na primeira execução do daemon novo.

---

## Métricas para o Prometheus

O `GET /v0/metrics` na Control API (com a mesma chave Bearer) retorna texto no formato Prometheus: requisições, volume e erros por modelo, tokens das respostas, durações, velocidade suavizada em tokens por segundo, ocupação da memória de vídeo das placas e os estados atuais dos modelos.

O scraper é configurado no `prometheus.yml` com `bearer_token`. Para os clientes na rede local, este é o ponto principal de observação, em vez de buscar no `log.txt`.

---

## Solução de problemas

- **Logs.** `journalctl --user -u llmhostd -f` e o `log.txt` no diretório de dados (rotação de 1 MiB). Para um relatório de problema, essa informação é útil em primeiro lugar: versões, escolhas de parâmetros, motivos das recusas, descargas e as linhas `orphan:`.
- **"Porta ocupada".** As portas 7330 ou 7331 já estão ocupadas por outro processo. Altere a porta no `llmhost.conf` e execute `systemctl --user restart llmhostd`.
- **O modelo "não cabe".** Escolha no catálogo um quant mais leve — as variantes estão ordenadas em ordem crescente —, ou um modelo de tamanho menor. Para cada variante, é indicado o volume de memória de vídeo necessário.
- **"Repositório não encontrado, privado ou precisa de token".** O repositório é privado. Obtenha um token gratuito no huggingface.co e defina o `HF_TOKEN`.
- **"O segundo daemon não inicia".** O daemon já está em execução: por diretório de dados é admitida uma única instância, o que é controlado pelo bloqueio do arquivo de pid.
- **O motor "não é o mesmo" após a atualização do aplicativo.** A versão fixada é guardada no `engine-release` e sobrevive às atualizações. A divergência entre a versão fixada e a efetivamente instalada é visível no `lhctl engine status` — os campos `installed_release` e `mismatch`.

---

## Documentação

- [CLI-linux.md](CLI-linux.md) — referência prática: modo em tela cheia, todos os comandos do lhctl, exemplos de curl para a Control API, configuração, diagnóstico.
- [API.md](API.md) — o contrato completo da API compatível com OpenAI e da Control API.
- [vs-ollama.md](vs-ollama.md) — medições e comparação com o Ollama.
- [RELEASE_NOTES.txt](../RELEASE_NOTES.txt) — o que há de novo no release atual.

---

## Licença

A partir da 0.7.0, o projeto é distribuído sob a **GNU Affero General Public License v3.0 only** (AGPL-3.0-only; o texto completo está em [LICENSE](../LICENSE)). São permitidos o uso, o estudo, a modificação e a redistribuição livres — inclusive no mercado empresarial e por pessoas jurídicas; o requisito essencial é um só: os derivados e as combinações permanecem sob a AGPL-3.0 com código-fonte aberto, e, ao se oferecer acesso à versão modificada pela rede, o seu código-fonte é oferecido aos usuários dessa rede (seção 13 da licença). "Only" significa que as revisões futuras da licença não se aplicam ao programa — apenas a versão 3. O texto canônico é o original em inglês no LICENSE; as traduções (inclusive a russa) não são oficiais.

Histórico das licenças do projeto: os releases até o v0.6.0-beta11 inclusive foram distribuídos sob a dupla GNU GPL (v2 — uso pessoal, v3 — negócios); a linha v0.6.0-beta12 — v0.6.0-beta23 — sob a licença proprietária v1.2 (uso e modificação pessoais não comerciais sem consulta prévia, o restante mediante autorização por escrito do titular dos direitos). Os termos das licenças são irrevogáveis: as cópias recebidas permanecem sob as condições em que foram recebidas. O pedido aos usuários é um só — não usar o software para causar dano: o que for ilegal em qualquer jurisdição aplicável está fora do espírito do projeto.

O motor llama.cpp é distribuído sob a licença MIT (github.com/ggml-org/llama.cpp). Ele não faz parte da distribuição: o motor é instalado à parte (na instalação do aplicativo ou pelo comando `lhctl engine install`) e permanece sob a sua própria licença. O motor de imagens sd-server (stable-diffusion.cpp) também tem licença MIT: ele é instalado à parte (`lhctl engine install sd`), e a licença do projeto original vem no seu arquivo. Os modelos de redes neurais são conteúdo de terceiros: os seus termos são definidos pelos seus titulares; a licença do projeto não se aplica a eles.
