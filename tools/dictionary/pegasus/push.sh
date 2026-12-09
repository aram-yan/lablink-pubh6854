#!/usr/bin/env bash
# Copy this worktree's code and the improved LLM lists to Pegasus, next to (not over)
# the Sonnet-parity runs: code in ~/lablink-llm/code-near (or CODE_FOLDER), lists in
# ~/lablink-llm/inputs/near. Goes through Aram's shared SSH connection (the one his
# sshfs mounts use; it never prompts). The lists hold LOINC names: home folder, 0700.
#   bash tools/dictionary/pegasus/push.sh [LISTS_DIR] [CODE_FOLDER]
# LISTS_DIR (default results/dictionary_apply/llm_prompt) holds the output of
# tools/dictionary/llm_prompt_inputs.py (--part dev, and --part test when made).
# CODE_FOLDER (default code-near) is the folder
# under ~/lablink-llm the code goes to; use another one while a job runs from it.
# PEGASUS_LOGIN (environment) is the account, user@pegasus.arc.gwu.edu.
# Elsewhere than Pegasus use tools/dictionary/run_llm.sh instead.
set -euo pipefail
cd "$(dirname "$0")/../../.."
lists="${1:-results/dictionary_apply/llm_prompt}"
dest="${2:-code-near}"
case "$dest" in */*|..|.|"") echo "CODE_FOLDER: a plain folder name" >&2; exit 2 ;; esac
peg() { ssh -o ControlPath="$HOME/.ssh/ctrl/%C" -o ControlMaster=no -o BatchMode=yes \
  "${PEGASUS_LOGIN:?set PEGASUS_LOGIN=user@pegasus.arc.gwu.edu}" "$@"; }
export COPYFILE_DISABLE=1
tarc() { tar --no-xattrs --no-mac-metadata --exclude __pycache__ --exclude '._*' -cf - "$@"; }
peg "umask 077; rm -rf ~/lablink-llm/$dest; mkdir -p ~/lablink-llm/$dest ~/lablink-llm/inputs/near"
tarc src tools/dictionary/pegasus tools/evaluation/split.json \
  | peg "umask 077; tar -C ~/lablink-llm/$dest -xf -"
# the dev lists, and the test lists once llm_prompt_inputs.py --part test made them
files=(candidates_final_dict_crossfit_dev.parquet catalog_final_dev.parquet)
[ -f "$lists/candidates_final_dict_test.parquet" ] \
  && files+=(candidates_final_dict_test.parquet catalog_final_test.parquet)
tarc -C "$lists" "${files[@]}" | peg 'umask 077; tar -C ~/lablink-llm/inputs/near -xf -'
peg "chmod -R go-rwx ~/lablink-llm/$dest ~/lablink-llm/inputs/near
     PYTHONPATH=~/lablink-llm/$dest/src ~/lablink-llm/env/bin/python -c 'import lablink.cli' \
       && echo 'code imports'
     find ~/lablink-llm/$dest ~/lablink-llm/inputs/near -type f | wc -l"
