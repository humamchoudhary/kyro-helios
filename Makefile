UV ?= uv

# Number of GPUs to use. The model is sharded across them when sharding.shard is true.
NGPU ?= 1

.PHONY: install install-train install-infer lock prepare-data train test eval infer model version notebook-train notebook-init clean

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
# make train NGPU=1              (single GPU)
train: install
	clear
	$(UV) run torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) scripts/train.py $(ARGS)

# Build the model on the GPU(s), run one forward pass and print a summary
# make model                     (sharded across NGPU GPUs)
# make model NGPU=1              (single GPU)
model:
	$(UV) run torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) src/helios/models/model.py $(ARGS)

# make infer ARGS='"The history of science" --max-new-tokens 80'
infer:
	$(UV) run --no-default-groups python scripts/infer.py $(ARGS)

eval:
	$(UV) run python scripts/eval.py $(ARGS)

test:
	$(UV) run pytest -q $(ARGS)

notebook-train: install
	$(UV) run torchrun --standalone --nnodes=1 --nproc-per-node=$(NGPU) src/helios/models/model.py $(ARGS)

clean:
	rm -rf .venv
	find . -type d -name "__pycache__*" -prune -exec rm -rf {} +
