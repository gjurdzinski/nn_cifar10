# Run the 2016 Python 2.7 notebooks in Docker. See README.md.

DOCKER   ?= docker
IMAGE    ?= nn-cifar10
PLATFORM ?= linux/amd64
PORT     ?= 8888

DATA_DIR := data
CACHE    := .cache
DATASET  := $(DATA_DIR)/cifar10.hdf5

# Attach a terminal only when make itself runs in one.
TTY := $(shell [ -t 0 ] && echo -it)

# Run as the current user with the repository mounted at /work. HOME points
# into .cache/ so that Theano's compile cache is kept between runs.
DOCKER_RUN = $(DOCKER) run --rm $(TTY) --platform $(PLATFORM) \
	--user "$$(id -u):$$(id -g)" -e HOME=/work/$(CACHE)/home \
	-v "$(CURDIR)":/work

.DEFAULT_GOAL := help
.PHONY: help build data run score clean

help: ## Show available targets
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-8s %s\n", $$1, $$2}'

build: ## Build the Docker image (Python 2.7, Theano, Lasagne, Fuel, Jupyter)
	$(DOCKER) build --platform $(PLATFORM) -t $(IMAGE) .

data: $(DATASET) ## Download CIFAR-10 (163 MB) and convert it to Fuel's HDF5 format

$(DATASET): | build
	mkdir -p $(DATA_DIR) $(CACHE)/home
	$(DOCKER_RUN) $(IMAGE) sh -c 'fuel-download cifar10 -d $(DATA_DIR) && fuel-convert cifar10 -d $(DATA_DIR) -o $(DATA_DIR) && fuel-download cifar10 -d $(DATA_DIR) --clear'

run: build data ## Start Jupyter Notebook on http://127.0.0.1:8888
	mkdir -p $(CACHE)/home
	$(DOCKER_RUN) -p 127.0.0.1:$(PORT):8888 $(IMAGE)

score: ## Compute the error rate of the committed test_predictions file
	@awk '{ n++; if ($$1 != $$2) e++ } END { printf "%d of %d test images misclassified: %.2f%% error rate\n", e, n, 100 * e / n }' test_predictions

clean: ## Remove the dataset and caches created by this Makefile
	rm -rf $(DATA_DIR) $(CACHE)
