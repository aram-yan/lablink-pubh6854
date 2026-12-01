#!/usr/bin/env bash
# Copy this worktree's code and the improved LLM lists to Pegasus, next to (not over)
# the Sonnet-parity runs: code in ~/lablink-llm/code-near, lists in
# ~/lablink-llm/inputs/near. Goes through Aram's shared SSH connection (the one his
# sshfs mounts use; it never prompts). The lists hold LOINC names: home folder, 0700.
#   bash tools/dictionary/pegasus/push.sh [LISTS_DIR]
# LISTS_DIR (default results/dictionary_apply/llm_prompt) holds the output of
# tools/dictionary/llm_prompt_inputs.py.
set -euo pipefail
cd "$(dirname "$0")/../../.."
lists="${1:-results/dictionary_apply/llm_prompt}"
peg() { ssh -o ControlPath="$HOME/.ssh/ctrl/%C" -o ControlMaster=no -o BatchMode=yes \
  g27465481@pegasus.arc.gwu.edu "$@"; }
export COPYFILE_DISABLE=1
tarc() { tar --no-xattrs --no-mac-metadata --exclude __pycache__ --exclude '._*' -cf - "$@"; }
peg 'umask 077; rm -rf ~/lablink-llm/code-near; mkdir -p ~/lablink-llm/code-near ~/lablink-llm/inputs/near'
tarc src tools/dictionary/pegasus tools/evaluation/split.json \
  | peg 'umask 077; tar -C ~/lablink-llm/code-near -xf -'
tarc -C "$lists" candidates_final_dict_crossfit_dev.parquet catalog_final_dev.parquet \
  | peg 'umask 077; tar -C ~/lablink-llm/inputs/near -xf -'
peg 'chmod -R go-rwx ~/lablink-llm/code-near ~/lablink-llm/inputs/near
     PYTHONPATH=~/lablink-llm/code-near/src ~/lablink-llm/env/bin/python -c "import lablink.cli" \
       && echo "code imports"
     find ~/lablink-llm/code-near ~/lablink-llm/inputs/near -type f | wc -l'
