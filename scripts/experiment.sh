#!/bin/bash
# Run the sections of an experiment config into an output folder, extra arguments override the config, e.g.
#   scripts/experiment.sh experiments/aphp-camembert-aphp.yml runs/aphp-camembert-aphp-43 --vars.seed=43
set -euo pipefail
config=$1
args=(--config "$config" --vars.output_dir="$2" "${@:3}")

# The public model trains on synthetic notes, which we generate from the templates into the output folder first
if grep -q "^prepare-data:" "$config"; then
  uv run eds-pseudo prepare-data "${args[@]}"
fi
# Since Presidio and its spaCy model don't install next to eds-pseudo, we run predict_presidio.py in the environment
# that its header declares
if grep -q "^presidio:" "$config"; then
  uv run --script "$(dirname "$0")/predict_presidio.py" "${args[@]}"
fi
# Since a model packaged with another eds-pseudo (model 0.4 of Hugging Face) can't share a process with this one, we
# write its predictions in a separate process
if grep -q "^predict:" "$config"; then
  uv run python "$(dirname "$0")/predict_package.py" "${args[@]}"
fi
if grep -q "^train:" "$config"; then
  uv run eds-pseudo train "${args[@]}"
fi
uv run eds-pseudo evaluate "${args[@]}"
