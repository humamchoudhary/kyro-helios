UV ?= uv

.PHONY: install install-train install-infer lock prepare-data train exp exp-show plots model infer test clean

install: install-train

install-train:
	$(UV) sync

install-infer:
	$(UV) sync --no-default-groups

lock:
	$(UV) lock

prepare-data:
	$(UV) run python scripts/prepare_data.py $(ARGS)

# make train                     (resume: make train ARGS="--resume artifacts/checkpoints/<run>")
# Settings: configs/train/config.yaml + configs/model/config.yaml. Saved as a DVC experiment when it ends.
train:
	$(UV) run python scripts/train.py $(ARGS)

# Run the DVC pipeline (prepare -> train) as a tracked experiment
# make exp ARGS="-S 'configs/train/config.yaml:optimizer.learning_rate=3e-4'"
exp:
	$(UV) run dvc exp run $(ARGS)

exp-show:
	$(UV) run dvc exp show $(ARGS)

# HTML plots of the DVCLive metrics (make plots ARGS="diff <exp-a> <exp-b>" to compare)
plots:
	$(UV) run dvc plots $(if $(ARGS),$(ARGS),show)

# Build the model from configs/model/config.yaml, run a timed forward pass and print its size
model:
	$(UV) run python src/helios/model/model.py $(ARGS)

# make infer ARGS='"The history of science" -n 80'
infer:
	$(UV) run python scripts/infer.py $(ARGS)

test:
	$(UV) run pytest -q $(ARGS)

clean:
	rm -rf .venv
	find . -type d -name "__pycache__*" -prune -exec rm -rf {} +
