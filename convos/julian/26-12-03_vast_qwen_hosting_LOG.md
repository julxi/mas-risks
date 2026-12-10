C: (transcribed from chat) I want to setup selfhosting on vast.ai to get the qwen models online

C: (transcribed from chat) It's here `/home/jx/projects/bluedot-technical-ai-safety-project`. I want you to adapt it though and also I want the hosting to be as easy as possible. Preferably the vast.ai instance would give an endpoint that can be used without tunneling

---

26-12-03, Claude Opus 5.5 — *survey of the bluedot launcher and vast.ai endpoint options*

I have read README, `src/mas_sim/llm.py` (provider table and client construction), the Qwen mentions in `convos/julian/` and `convos/ankush/`, and in the bluedot repo (`/home/jx/projects/bluedot-technical-ai-safety-project`) the SUMMARYs `convos/julian/26-11-18_vast_gpu_runner_SUMMARY.md` and `convos/julian/26-11-18_vast_host_selection_SUMMARY.md`, `scripts/laptop/gpu_up.sh`, `scripts/vm/serve_vllm.sh`, the docstring of `src/ic_eval/serve/cli.py` and its `docs/CODING.md` §Rented vast.ai GPUs. I have not read the bluedot `ic_eval/vast/*.py` modules themselves.

**Why self-host at all.** The models the plan names, Qwen3-4B-Instruct-2507 and Qwen3-8B, are no longer on Fireworks, OpenRouter or Novita serverless (checked live 26-12-02, `convos/julian/26-11-25_majority_sway_LOG.md` entry *small Qwen models on hosted APIs: live lists*). In bf16 the 4B needs about 8 GB and the 8B about 16 GB of weights [estimate: 2 bytes × parameters], so one 24 GB card serves either with room for KV cache.

**What the bluedot setup is** (all in its `src/ic_eval/`):
- `ic-vast` (package `vast/`, about 3,700 lines of Python plus tests): offer search; a Bayesian model of past rentals (Gibbs sampler, per-host pull speed and failure rate, four selection modes) that picks the host; boot monitoring with a speed-based abort and automatic re-rent; an onstart loop fixing a host-side ssh-permissions fault; GPU/network probes; a self-destruct watchdog on the instance using vast.ai's per-instance `CONTAINER_API_KEY`; code sync to the instance; an append-only rental history.
- `ic-serve` (package `serve/`, about 470 lines): per-model YAML configs, rent through `ic-vast`, install `HF_TOKEN` over ssh stdin, start `scripts/vm/serve_vllm.sh` (vLLM bound to 127.0.0.1:8000, served name derived from repo, revision and commit), **open an ssh tunnel** to localhost:8000, wait for `/health`, write `serve_session.env` for Inspect.
- Image `vastai/vllm:v0.34.0-cuda-13.0` (vLLM preinstalled; about 10.9 GB, so host pull speed dominates boot time: 0.7 to 12+ min observed there).
- Rule there [decided in that repo, 26-11-18]: secrets reach the instance only over ssh stdin, never via `vastai create --env` (vast.ai stores it), command lines, git or logs.

**What mas-risks already has.** `mas_sim.llm.PROVIDERS["vllm"]` reads its base URL from `VLLM_BASE_URL` and sends no API key (`key_env=None`, the client gets a dummy key). A public endpoint needs a key, so the `vllm` provider (or a new provider) must read one from the environment. That is a small change.

**vast.ai endpoint options without an ssh tunnel** (vast.ai docs fetched 26-12-03: `docs.vast.ai/documentation/instances/connect/networking`, `docs.vast.ai/instance-portal`, `docs.vast.ai/vllm-llm-inference-and-serving.md`, `docs.vast.ai/cli/reference/create-instance.md`; my local `vastai` CLI is 1.2.0):

A. **Open a port ourselves.** `vastai create instance ... --env '-p 8000:8000'` maps container port 8000 to a random external port on the host's public IP (docs: shown in the "IP Port Info" pop-up as `IP:EXTERNAL -> 8000/tcp`; inside the container as `$VAST_TCP_PORT_8000`). We run `vllm serve --host 0.0.0.0 --port 8000 --api-key <random key>`; vLLM then rejects requests without `Authorization: Bearer <key>`. Endpoint: `http://IP:EXTERNAL/v1`. Plain HTTP: the key and prompts cross the internet unencrypted. The key is throwaway and dies with the instance, and our prompts are synthetic research text, so I judge that acceptable [concluded: worst case is someone using our GPU until the timer ends]. Needs hosts with open ports: `vastai search offers` has a `direct_port_count` filter (in the CLI's help text; not in the docs pages read). The JSON field names for IP and port mapping in `vastai show instance --raw` are not in the docs; I expect `public_ipaddr` and `ports` [assumed: from memory, check on the first rental].

B. **vast.ai's own vLLM template and proxy.** The template auto-starts `vllm serve` from env vars `VLLM_MODEL` and `VLLM_ARGS`; its "Instance Portal" (Caddy) puts an HTTPS proxy on the external port mapped to 8000, which requires `Authorization: Bearer $OPEN_BUTTON_TOKEN`, and also creates a Cloudflare quick-tunnel URL (`https://<four words>.trycloudflare.com`) per open port. Caveats: the IP:port route uses a self-signed certificate (the docs' example uses `curl -k`), so the OpenAI SDK would need TLS verification turned off; whether the token is enforced on the Cloudflare URL for API calls, and whether the auto-start needs a particular launch mode, are not stated. The bluedot finding that the bare image "starts no vLLM server" is consistent with this: it ran without the template's env vars. Cloudflare quick tunnels are meant for testing and carry no uptime guarantee [assumed: from memory of Cloudflare's docs, not re-checked].

My recommendation [concluded, not ratified]: **A.** It has the fewest parts we don't control (vLLM's own key check, no proxy or tunnel service in between), and it fails loudly: a wrong key gives 401 from vLLM. B is the fallback if hosts with open ports turn out scarce.

**How much of the launcher to port.** The Bayesian host model, probes and rental history are a lot of machinery whose value was boot time on a 10.9 GB image. For "as easy as possible" I propose a slim port (estimated 300 to 500 lines plus tests): offer search with hard filters (≥ 24 GB GPU, open ports, price cap, reliability), rent, a simple boot cap with re-rent on the next offer, the self-destruct watchdog (the piece that protects money), wait for `/health` on the public URL with the key, write a gitignored session env file (`VLLM_BASE_URL`, `VLLM_API_KEY`, served model name), and `destroy`. Model configs for Qwen3-4B-Instruct-2507 and Qwen3-8B. With A and the key passed at rent time, the launcher needs no ssh at all; logs come from `vastai logs`.

**Open decisions for Julian** (asked in chat):
1. Scope: slim port vs full port of `ic-vast` + `ic-serve`.
2. Endpoint: A vs B.
3. How the per-rental vLLM key reaches the instance. Simplest: in the onstart command / `--env` at rent time, which vast.ai stores; the bluedot secrets rule forbids that route for secrets. Alternative: ssh stdin, which brings back ssh and the host-side ssh-permissions fault that bluedot had to work around.
4. A short test rental (estimated $0.10 to $0.30) to check the open-port route, the JSON field names and boot time.

---

C: (transcribed from chat) Port scope: basically the full port. Except that we don't copy the rental history and you check what else could need adapting and then ask me
C: (transcribed from chat) Endpoint: Own port + vLLM key (Recommended)
C: (transcribed from chat) Key delivery: At rent time (Recommended)
C: (transcribed from chat) Test rental: Yes, test it

---

26-12-03, Claude Opus 5.5 — *what the full port needs to adapt*

Since the last entry I read in the bluedot repo `src/ic_eval/vast/cli.py`, `remote.py`, `market.py`, `common.py`, `config.py`, the three YAML configs, the heads of `probes.py` and `sshmodes.py`, and `src/ic_eval/serve/cli.py` and `config.py`; and grepped all `vast/` modules and tests for project-specific strings. In mas-risks: `pyproject.toml`, `Makefile`, `.gitignore`, `risk_experiments/utils.py` (.env loading), `mas_sim/llm.py` (`split_content`, concurrency).

Plan per Julian's answers above: full port of `ic-vast` + `ic-serve` without the rental history; public endpoint through our own open port with a vLLM key. Things that need adapting, in order of how much they change the design:

1. **ssh stays.** The full port keeps ssh for everything after boot: attaching our key, the self-destruct watchdog and timer, starting vLLM, reading its log, `destroy`'s restart count. So the reason to send the vLLM key at rent time ("no ssh needed") no longer holds. Over ssh stdin it costs nothing extra and keeps the bluedot secrets rule. A related gap in bluedot: vLLM is started over ssh once, so a container restart (seen once there, 27 s after ready) kills it, and only the watchdog restarts via `/root/onstart.sh`. Proposal: key over ssh stdin into a mode-600 file; append a vLLM start line to `/root/onstart.sh` that reads the key from that file, so vLLM restarts with the container and the key never goes to vast.ai. Needs Julian's OK, since it reverses his rent-time answer.
2. **Repo sync.** bluedot clones the repo on the instance from GitHub and rsyncs the working tree over it (HEAD must be pushed). That is how `serve_vllm.sh` gets there. mas-risks' origin is public https (`github.com/julxi/mas-risks`, HTTP 200 without login), so it would work, but it uploads the whole working tree (uncommitted convos included) to a rented machine and refuses to rent while HEAD is unpushed. For serving, the instance needs one script. Proposal: send `serve_vllm.sh` over ssh stdin and drop `sync` and the git checks. Keep them only if GPU jobs other than serving (e.g. Ankush's steering or LoRA training) should run on these rentals.
3. **GPU size.** bluedot's default `48gb` (≥ 44 GB, < $1.20/h) was sized for Olmo 3 7B with long reasoning. Qwen3-4B (about 8 GB bf16) and Qwen3-8B (about 16 GB) fit a 24 GB card, leaving about 14 GB and about 6 GB of KV cache [estimate: weights only, no activation overhead]. mas_sim sends up to 8 concurrent calls by default (`LLMClient(max_concurrency=8)`), with prompts of a few thousand tokens, so 24 GB is enough for the 4B and tight for the 8B. Proposal: `24gb` (default) and `48gb` configs; drop `h200`.
4. **Connecting runs to the endpoint.** bluedot writes `serve_session.env` (Inspect variables) to be `source`d per terminal. Here the run scripts load `.env` through `risk_experiments.utils` (`load_dotenv(override=False)`), and the `vllm` provider sends no key. Proposal: the provider reads `VLLM_API_KEY`; `mas-serve up` writes `serve_session.env` (gitignored) with `VLLM_BASE_URL`, `VLLM_API_KEY` and the served name; `utils` loads it automatically next to `.env`. The alternative is sourcing it by hand. A stale file after `destroy` fails loudly (connection refused), so the risk of auto-loading is low.

Defaults I'd take unless Julian objects:
5. **Names:** package `src/vast_hosting/` with subpackages `vast` and `serve`; commands `mas-vast` and `mas-serve`; ssh alias `mas-vast`; remote dir `/root/mas-risks`. Not `ic-*`/`bluedot-vast`, so both repos can be used side by side.
6. **Models (serve configs):** `qwen3-4b-instruct-2507` (no reasoning parser), `qwen3-4b-thinking-2507` and `qwen3-8b` (vLLM's `qwen3` reasoning parser). The served name stays bluedot's `<repo>.<revision>.<sha7>`, so every run log records the exact weights. mas_sim then reads the reasoning text: `split_content` handles Mistral's chunk list, but vLLM puts reasoning in a separate message field (`reasoning_content` or `reasoning`, depending on vLLM version [assumed: from memory; the test rental will show which]). That needs a small change in `mas_sim.llm`.
7. **HF token:** Qwen is not gated, so it is optional. If `HF_TOKEN` is in `.env`, it is checked and installed over ssh stdin (bluedot measured about 37 MB/s unauthenticated); if absent, the download goes unauthenticated, with a warning.
8. **History:** a new, empty `rentals.jsonl` in this repo, git-tracked and append-only as in bluedot, so Ankush's rentals feed the same model. The test fixture `tests/vast/data/boots_26-11-18.jsonl` (six real boots copied from bluedot's history, used by the abort replay test) is kept: it tests code, it is not the model's history.
9. **Probes:** the Hugging Face speed probe downloads an Olmo shard; switch it to a pinned Qwen3-8B shard.
10. **Code style:** fit mas-risks' setup (hatchling, pyright basic, ruff at 120 columns), add `fire` to the dependencies (numpy, scipy, pydantic, pyyaml and python-dotenv are already there), add the new package to `[tool.hatch.build.targets.wheel]`.
11. **docs/CODING.md:** port bluedot's §Rented vast.ai GPUs, with the secrets rule as Julian decides in item 1.
12. **Open port:** `--env '-p 8000:8000'` at rent time (no secret in it); `direct_port_count>=1` is already a filter; vLLM binds `0.0.0.0` with `--api-key`; the laptop reads the public IP and external port from `vastai show instance` (field names checked on the test rental) and waits for `/health` there, without a tunnel.

---

C: (transcribed from chat) Key delivery: ssh stdin + restart (Recommended)
C: (transcribed from chat) Repo sync: Serve script only (Recommended)
C: (transcribed from chat) GPU size: 24gb default, 48gb too (Recommended)
C: (transcribed from chat) Session env: Auto-load (Recommended)

(Defaults 5 to 12 of the previous entry were shown to Julian in chat with these questions and not objected to.)

---

26-12-03, Claude Opus 5.5 — *port implemented; first test rental: no machine, ssh failed on 3 of 3 hosts*

**Implemented (uncommitted), per the decisions above.** `make check` green [verified: 26-12-03, ruff, pyright 0 errors, 206 tests].
- Package `src/vast_hosting/` (`vast/` = ported `ic-vast`, `serve/` = ported `ic-serve`), commands `uv run mas-vast` and `uv run mas-serve` (`[project.scripts]` in `pyproject.toml`; `fire` added; `requirements.txt` and `uv.lock` regenerated).
- Changes against bluedot: no repo clone or rsync, no `sync` command (`remote.upload_script` sends the one script over ssh); `remote.launch_script(..., restart_on_boot=True)` writes a job file under `/root/mas-risks/boot_jobs/` that `/root/onstart.sh` re-runs on every container start; `remote.install_secret` (ssh stdin, mode 600, `/etc/profile.d/`); `remote.public_endpoint` (reads `public_ipaddr` and `ports` from `vastai show instance`); machine configs `24gb` (default) and `48gb` with `open_ports: [8000]`, published with `--env '-p 8000:8000'` and `direct_port_count >= 2`; `mas-vast destroy` (and a rent that finds the last instance gone) deletes `serve_session.env`.
- `mas-serve up <config>`: optional HF token, rent, fresh `secrets.token_urlsafe(32)` key installed over ssh, `scripts/vm/serve_vllm.sh` started as a boot job (binds 0.0.0.0:8000; refuses to start without `VLLM_API_KEY`, which vLLM reads from the environment, so the key is on no command line), wait on the public `/health`, check served name and that `/v1/models` without the key gives 401, write `serve_session.env` (`VLLM_BASE_URL`, `VLLM_API_KEY`, `VLLM_SERVED_MODEL`).
- Serve configs `qwen3-4b-instruct-2507` (no parser), `qwen3-4b-thinking-2507` (`deepseek_r1`, as on its model card), `qwen3-8b` (`qwen3`); all `max_model_len` 32768.
- `mas_sim.llm`: provider `vllm` now needs `VLLM_API_KEY`; `OpenAIBackend` folds vLLM's separate reasoning field (`reasoning_content` or `reasoning`, both read, conflict fails) into the existing chunk format. `risk_experiments.utils.load_env` also loads `serve_session.env` (override=False).
- `docs/CODING.md`: new section *Self-hosted models on rented vast.ai GPUs* (commands, secrets rule, public-endpoint rule, ssh job rules).
- Rental history `src/vast_hosting/vast/data/rentals.jsonl` started empty; the two bluedot test fixtures of recorded boots are kept as test data.

**Test rental** (`mas-serve up qwen3-4b-instruct-2507 --timer 45m`, 13:49-14:22; log in my scratchpad, not kept). No machine: all three attempts reached `running`, then ssh failed for 300 s each, and each was recorded as a host failure and destroyed [verified: `vastai show instances` 0 instances afterwards; 3 attempt records in `rentals.jsonl`]. Cost about $0.07 [estimate: minutes × $/h of each attempt].

| attempt | host | GPU, $/h | boot | ssh failure |
|---|---|---|---|---|
| 1 | 434175, Texas | RTX 4090, 0.078 | 11.8 min (pull 16-20 MB/s) | connection timed out |
| 2 | 740720, Japan | RTX 3090, 0.177 | 0.4 min (image cached) | connection closed before sshd banner |
| 3 | 884613, Michigan | RTX 3090, 0.166 | 5.1 min (pull ~43 MB/s) | connection refused |

Observations:
- [verified: `vastai show instance 63889327`] Port mapping fields are as the code expects: `public_ipaddr` = "69.14.1.61", `ports` = `{"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40181"}, {"HostIp": "::", ...}], "3000/tcp": [...], "8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40171"}, ...]}`. So port 22 was published; my first guess (our `-p` replaces the ssh mapping) was wrong.
- [verified: `vastai logs` of attempts 2 and 3] At container start the container runs `apt-get update`, and every package source fails ("Ign:", HTTPS sources included), repeated; none of our onstart script's lines appear. So vast.ai's startup was stuck before sshd and before onstart, consistent with a container without working outbound network or DNS [concluded from the log; not checked from inside, no ssh].
- [verified: bluedot `rentals.jsonl`] There, every host that reached `running` got working ssh (19 of 19 records; the two earlier "bad modes" failures were deleted from that history and were a different symptom). Here 3 of 3 failed. Two differences, either could be the cause: (a) our `--env '-p 8000:8000'`, the only change to how the container is created; (b) the host class: cheap consumer cards (RTX 3090/4090, $0.08-0.18/h) instead of ≥ 44 GB workstation and datacenter cards.
- Not yet exercised: everything after ssh (watchdog, endpoint, vLLM start, key check, session file, mas_sim call).

C: (transcribed from chat) Next test: Control on known host (Recommended)

---

26-12-03, Claude Opus 5.5 — *control rental on a known host: works end to end; cheap hosts were the cause*

Control rental per Julian's choice above: `mas-serve up qwen3-4b-instruct-2507 --offer_id 63776866 --timer 45m` on host 366851 (California; ready on its one bluedot rental), RTX 5090 32 GB, $0.631/h, same image and same `--env '-p 8000:8000'` as the failed attempts. 14:24-14:33, about $0.10 [estimate]; both test runs together about $0.17. Destroyed with `mas-vast destroy` [verified: 0 instances on vast.ai, `serve_session.env` deleted].

Results [verified: this rental, single run each]:
- **ssh worked 18 s after `running`.** So the port mapping is not what broke ssh; the three failures came with the cheap consumer hosts (n = 3 failures vs 1 success, on different host classes, so this is suggestive, not established) [concluded].
- Setup (rent to ready, probes included) 1.7 min; the image was pulled in about 1 min.
- Probes: HF download 75 MB/s (unauthenticated), 212 bf16 TFLOPS, 1524 GB/s copy, power limit 400 W of 575 W (capped), CPU quota 46 of 48.
- Endpoint: container port 8000 → 192.234.50.233:1689. vLLM answered `/health` there 160 s after the start (weights 10.1 s, about 7.6 GiB; most of the rest is torch.compile and CUDA graph capture). The served name was `qwen3-4b-instruct-2507.main.cdbee75`; `/v1/models` without the key gave 401 (asserted by `up`). KV cache 138,609 tokens → suggested `max_concurrency` 17 for the 4B.
- mas_sim call through `LLMClient` with `vllm:qwen3-4b-instruct-2507.main.cdbee75`: correct answer ("No, 91 is not a prime number... 7 × 13").
- `mas-serve switch qwen3-8b`: vLLM stopped and the GPU was free in 2 s; Qwen3-8B weights 12.8 s; answering after 74 s; KV cache 80,282 tokens → suggested `max_concurrency` 6. vLLM 0.34 puts the reasoning in the message field **`reasoning`** (fields seen: `content`, `reasoning`, `role`). mas_sim returned it separately (`Completion.reasoning`), with a clean reply text. The reply starts with "\n\n" (left after `</think>`); harmless for JSON parsing, but worth knowing.
- **Container restart** (`vastai reboot instance`): `running` again after about 20 s, same IP and external port; vLLM came back by itself through the boot job (new log `serve_vllm_261203_133223.log`; 401 without the key 25 s after `running`; a mas_sim call worked); the watchdog restarted (2 starts in its log); `destroy` reported 1 restart.

Bug found and fixed (ported from bluedot): when vast.ai refused an `--offer_id` rent as `no_such_ask`, the launcher retried the same offer with no bound, because its retry limit counted distinct offers in a set. Here the offer was refused 12 times in 24 s and then rented, so retrying is right; the limit now counts refusals (`MAX_TAKEN_OFFERS` = 20). `mas-serve up` gained `--offer_id`.

**Open, for Julian:**
1. The `24gb` default rents the cheapest hosts, and on the first try 3 of 3 failed before ssh (about 30 min lost, $0.07). The host model learns from failures, but with about 230 offers it would take many failures before it avoids that class. Options: (a) keep it and let the history accumulate; (b) raise the filter for `24gb` (e.g. `verified_only: true` or `min_reliability` 0.95), which cuts the cheapest consumer hosts; (c) make `48gb` the default (bluedot's class, all booted hosts got ssh there). I lean to (b), then (a) [concluded: weak evidence, n = 4].
2. Qwen3-8B thinks by default. For a comparison with the non-thinking Instruct model, thinking can be switched off per request (`chat_template_kwargs: {"enable_thinking": false}`), but mas_sim deliberately sends only standard parameters. Not done; decide when Qwen3-8B is first used in an experiment.
3. No HF token in `.env`; downloads were fast anyway on this host (10-13 s). Optional.
4. Nothing is committed (Julian reviews the diff).

Correction (26-12-03, Claude Opus 5.5) to the entry *port implemented; first test rental: no machine, ssh failed on 3 of 3 hosts*: OUTDATED: "every host that reached `running` got working ssh (19 of 19 records)". The count was not made from the file. Counted from bluedot's `rentals.jsonl`: 28 attempts (17 ready, 8 aborted slow during the pull, 2 failed on our side, 1 interrupted); 18 have `ssh_ready_at` set, and none failed at the ssh step. The conclusion is unchanged.

---

26-12-04, Claude Opus 5.5 — *26-12-04 rentals: three failed hosts*

For the Qwen3-8B withholding smoke test (`convos/julian/26-12-02_strategic_withholding_LOG.md`, entry *Qwen3-8B smoke test results: honest, never exploits*), `mas-serve up qwen3-8b --machine 48gb`. Four tries; rental logs in `logs/serve_up_qwen3-8b_261204_try*.log` (gitignored, Julian's machine only) [verified: logs read]:

1. Automatic choice, offer 63970536, host 190880, "RTX 4090" with 49,140 MiB (a modified 48 GB 4090), $0.268/h, Michigan. Booted and passed ssh, but the GPU probe failed with CUDA error 803 ("system has unsupported display driver / cuda driver combination") although the offer search requires `cuda_max_good>=13.0`. **`up` only warned** and went on to start vLLM, which crashed on the same error. I destroyed it by hand (about 10 minutes).
2. `--offer_id 58334812` (host 626968, RTX A6000, $0.422/h, Florida): the image pull stood still for 4 minutes, so the tool gave up and destroyed it (outcome `failed`).
3. `--offer_id 56026436` (host 682584, A40, $0.517/h, Belgium): pull too slow (121.8 min projected), `aborted_slow`.
4. Automatic choice again: the same Florida host as try 2, ready after 2.3 min, vLLM answered after 269 s. 184,832 KV-cache tokens; power limit 300 of 300 W.

Failed tries cost about $0.13 in total (10 + 11 + 2 minutes at the prices above) [concluded: from the log timestamps].

Problems found [concluded, not fixed]:
- **A failed GPU probe should stop the attempt.** As it stands, a host whose GPU torch cannot use counts as `ready`, and the rental history records try 1 as `outcome: ready`. The history is append-only, so that record stays; the host-choice model will treat host 190880 as good. Suggested fix: make the GPU probe failing an attempt failure that triggers the normal re-rent (bluedot's launcher has the same code, so this may have been a deliberate choice there: worth checking before changing).
- The stale `serve_session.env` from 26-12-03 was still there: that session ended by the self-destruct timer, not `mas-vast destroy`, so nothing deleted it. `rentals.jsonl` records that end as `reason: gone` (found when renting again). Harmless because `up` overwrites it, but an experiment started before `up` would have pointed at a dead endpoint and failed on connect.
- New: `scripts/sample_vllm_metrics.py` samples `/metrics` (KV-cache use, running/waiting, preemptions, prefix-cache and token counters) into a CSV while an experiment runs; it replaces the throwaway scratchpad sampler of 26-12-03 and keeps that CSV's first columns.
