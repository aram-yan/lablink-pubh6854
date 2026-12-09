# Local models for the LLM stage

Moved here from the README for the submission; the text is unchanged. It
describes the first local-model trial (2026-11-20 to 2026-11-22, dev items,
on a laptop). The final LLM runs used `gemma4:31b` on GPUs of GW's Pegasus
cluster instead (README, "The LLM stage").

## Setup and findings

`lablink adjudicate --backend local --model <ollama tag>` sends the same
prompt to a model served by [Ollama](https://ollama.com) on this computer
instead of the API: no key, no API cost, and the prompts are answered on this
computer. The candidate-set rule is unchanged. What differs from the API
runs: temperature 0, thinking off unless `--think`, and the reply held to the
answer's JSON schema unless `--no-json-schema`.

The runtime and the model weights stay out of the conda environment and out
of the repository. For the trial of 2026-11-20 they lived only inside a Linux
virtual machine (Lima, Ubuntu 24.04, 6 CPUs, 10 GiB, no host folder mounted)
that serves the Ollama port on `127.0.0.1:11434`. A Linux VM on a Mac has no
GPU, so the speeds measured there are CPU speeds. The VM keeps its internet
access (model downloads, Ubuntu updates); what it sends was not inspected.

Two memory limits showed up in that trial. Ollama's runner keeps finished
prompts in a RAM cache (limit 8 GiB by default), which filled the 10 GiB VM
within 25 items and got the runner killed; the service setting below turns
the cache off. And `gemma4:12b` needs more than 10 GiB just to load, so it
was run with the VM at 12 GiB (`limactl edit lablink-llm --memory=12` while
the VM is stopped). The sample results and speeds are in
`results/local_sample_comparison.tsv`.

A local run is not repeated exactly by another run: asked again in the full
dev run, the items of the 100-item sample did not all get the same code,
although the requests were identical and temperature is 0
(`results/local_consistency.tsv`). `tools/local_llm/repeat_probe.py` traced
this to the runner, which stores the processed beginning of earlier prompts
(llama.cpp context checkpoints) and starts later prompts from it. The same
items in the same order on a freshly loaded model gave the same replies word
for word; in reverse order they did not; with `LLAMA_ARG_CACHE_PROMPT=0` and
`LLAMA_ARG_CTX_CHECKPOINTS=0` added to the service settings every call
processed its whole prompt and the order stopped mattering
(`results/local_repeat_probe.tsv`). `LLAMA_ARG_CACHE_PROMPT=0` on its own
changed nothing; `LLAMA_ARG_CTX_CHECKPOINTS=0` on its own was not tried.

A run made with the default settings is therefore one draw. The full dev run
of `gemma4:12b` was made a second time with the two settings added (run
`adjudicate_local_gemma4-12b_dev_nocheckpoints`, 2026-11-21). The two full
runs give the same code on 899 of the 961 items and are right on 446
(default) and 441 of them (`results/local_consistency.tsv`), a difference
the paired test in `results/local_sample_pairs.tsv` does not tell from
chance. The settings changed which items get another answer, not how many
are right, at 32.5 instead of 28.0 seconds per call
(`results/local_sample_comparison.tsv`). There is one run per setting, so
the effect of the settings cannot be told apart from the spread between two
runs, and whether a second run with them returns the same 961 replies was
not tested beyond the probe's 12 items.

A run of every dev item takes hours per model on this hardware, long enough
to meet Ubuntu's daily unattended upgrade, which restarts the Ollama service
when it replaces a library the service uses. That happened near the end of
the full dev run of 2026-11-21 and the calls still to come failed. Failed
calls are not saved, so the same command run again asks only for those.

```bash
brew install lima
limactl start --name=lablink-llm --tty=false --vm-type=vz --cpus=6 --memory=10 --disk=50 \
    --mount-none --containerd=none template:ubuntu-24.04
limactl shell lablink-llm -- sh -c 'curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.16 sh'
limactl shell lablink-llm -- sh -c 'sudo mkdir -p /etc/systemd/system/ollama.service.d &&
    printf "[Service]\nEnvironment=\"LLAMA_ARG_CACHE_RAM=0\"\n" |
    sudo tee /etc/systemd/system/ollama.service.d/cache.conf >/dev/null &&
    sudo systemctl daemon-reload && sudo systemctl restart ollama'
limactl shell lablink-llm -- ollama pull qwen3.5:9b
bash tools/local_llm/run_samples.sh qwen3.5:9b # the 25-item dev sample -> results/metrics_adjudicate_local_*.json
                                               # (SAMPLE=100 in front for 100 dev items, SAMPLE=all for all 961)
python tools/local_llm/compare_sample.py       # next to the API runs on the same items
                                               # -> results/local_sample_comparison.tsv, and every two
                                               # models item by item -> results/local_sample_pairs.tsv
python tools/local_llm/consistency.py          # the same model asked twice (a sample against the full run):
                                               # how many answers repeat -> results/local_consistency.tsv
python tools/local_llm/probe_memorization.py qwen3.5:9b   # closed book, no candidates: does the model already
                                               # know the gold mapping? -> results/local_memorization_probe.tsv
python tools/local_llm/repeat_probe.py gemma4:12b --condition default   # 12 dev items in order, again, and
                                               # reversed: does the reply depend on what was asked before?
                                               # -> results/local_repeat_probe.tsv
SAMPLE=all RUN_SUFFIX=_nocheckpoints bash tools/local_llm/run_samples.sh gemma4:12b   # every dev item again,
                                               # after adding LLAMA_ARG_CACHE_PROMPT=0 and
                                               # LLAMA_ARG_CTX_CHECKPOINTS=0 to the service settings above
limactl stop lablink-llm                       # `limactl delete lablink-llm` removes the VM and the weights
```
