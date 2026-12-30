// Различение падений по stderr-кольцу: OOM ствола против падения по черновику.
// Кейс 07.10: чужая MTP-голова ловила cudaMalloc OOM («failed to create MTP
// context») — failover винил память ствола и закольцовывался (502-буря).
#include "proc.h"

#include <string>

#ifndef _WIN32
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <thread>
#endif

using lh::proc::looks_oom;
using lh::proc::looks_draft_failure;

#ifndef _WIN32

// Дети не переживают демон даже при SIGKILL — и при этом живой ребёнок не
// умирает вместе с коротким воркером, который его спавнил (кейс 07.10:
// PR_SET_PDEATHSIG на породившем потоке давал «healthy в 1 с, зомби в 2 с»).
// Обе половины проверяются одним опытом: «демон» (промежуточный процесс)
// спавнит ребёнка из потока, который тут же завершается, и живёт дальше;
// тест убивает его SIGKILL и ждёт смерти ребёнка.
static int daughters_die_with_parent() {
  if (::access("/bin/sleep", X_OK) != 0) return 0; // нечего проверять
  int fd[2];
  if (::pipe(fd) != 0) return 20;
  pid_t daemon = ::fork();
  if (daemon < 0) return 21;
  if (daemon == 0) {
    ::close(fd[0]);
    // Ребёнок — намеренно утёкший: деструктор Child останавливает дитя, а нам
    // нужен живой процесс, который переживёт свой поток-спавнер.
    auto* child = new lh::proc::Child();
    std::thread([child] { child->start("/bin/sleep", {"300"}, {}); }).join();
    pid_t k = (pid_t)child->pid();
    ssize_t put = ::write(fd[1], &k, sizeof k);
    (void)put;
    for (;;) ::pause(); // ждём SIGKILL от теста
  }
  ::close(fd[1]);
  pid_t spawned = 0;
  ssize_t got = ::read(fd[0], &spawned, sizeof spawned);
  ::close(fd[0]);
  if (got != (ssize_t)sizeof spawned || spawned <= 0) {
    ::kill(daemon, SIGKILL);
    ::waitpid(daemon, nullptr, 0);
    return 22;
  }
  // Половина первая: воркер, спавнивший ребёнка, уже завершился — ребёнок жив.
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  if (::kill(spawned, 0) != 0) {
    ::kill(daemon, SIGKILL);
    ::waitpid(daemon, nullptr, 0);
    return 23; // pdeathsig привязан к потоку, а не к процессу — регресс 07.10
  }
  // Половина вторая: жёсткая смерть «демона» уносит ребёнка (SIGKILL не
  // ловится обработчиками — работает только привязка к смерти процесса).
  ::kill(daemon, SIGKILL);
  ::waitpid(daemon, nullptr, 0);
  for (int i = 0; i < 60; ++i) { // до 6 с
    if (::kill(spawned, 0) != 0) return 0; // ESRCH — умер
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  ::kill(spawned, SIGKILL); // прибираем за собой, чтобы не копить сирот
  return 24;
}

#endif // _WIN32

// Репродукция TURBO с чужой головой (07.10): OOM-строка соседствует с MTP.
static const char* kTurboTail =
    "llama_model_load_impl: compute buffer size 1.8 GiB\n"
    "CUDA error: out of memory\n"
    "  cudaMalloc failed: out of memory\n"
    "srv_log: failed to create MTP context\n";

// Честная несовместимость головы: GGML_ASSERT без OOM.
static const char* kWidthAssert =
    "GGML_ASSERT: ggml/src/ggml.c:123: MTP input row width must match the "
    "target h_nextn width\n"
    "could not attach MTP module to model\n";

// Чистый OOM ствола: веса не влезли, draft ни при чём.
static const char* kTrunkOom =
    "llama_model_load_impl: loading model took 1321 ms\n"
    "llama_context: unable to allocate CUDA0 buffer\n"
    "llama_context: failed to allocate compute buffers\n";

int main() {
  // looks_oom — как раньше, плюс OOM из MTP-эпизода.
  if (!looks_oom("CUDA error: out of memory")) return 1;
  if (!looks_oom(kTrunkOom)) return 2;
  if (!looks_oom(kTurboTail)) return 3;
  if (looks_oom("loading model took 1321 ms")) return 4;

  // Вина draft — все три формата из репродукции, включая регистр и соседний OOM.
  if (!looks_draft_failure(kTurboTail)) return 10;
  if (!looks_draft_failure(kWidthAssert)) return 11;
  if (!looks_draft_failure("srv_log: failed to load draft model 'mtp-x.gguf'")) return 12;
  if (!looks_draft_failure("draft model load failed")) return 13;

  // Чистый OOM ствола — НЕ вина draft: чернить черновик по нему нельзя.
  if (looks_draft_failure(kTrunkOom)) return 14;
  if (looks_draft_failure("loading model took 1321 ms")) return 15;
  // «mtp» в имени файла/модели — не маркер падения.
  if (looks_draft_failure("loading model mtp-Qwen3.8-27B-Q4_0.gguf")) return 16;

#ifndef _WIN32
  // Спавн через поток-якорь: ребёнок жив после смерти спавнившего потока и
  // умирает вместе с процессом-родителем (в том числе при SIGKILL).
  if (int rc = daughters_die_with_parent()) return rc;
#endif
  return 0;
}
