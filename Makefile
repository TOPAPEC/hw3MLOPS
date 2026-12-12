PROJECT ?= nimbus-hw3
CONFIG ?= baseline
SUITE ?= all
REPEATS ?= 2
CONCURRENCY ?= 1 4 8
LOCAL_MODEL ?= 0
EVAL_PYTHON ?= uv run --no-project --python 3.12 --with httpx==0.28.1 python
DC = docker compose -p $(PROJECT)
TEST_DC = docker compose -p $(PROJECT)-test

ifeq ($(LOCAL_MODEL),1)
UP = MODEL_URL=http://model:8080/v1 $(DC) --profile local-model
else
UP = $(DC)
endif

.PHONY: up health seed test eval load down clean release release-real

up:
	AGENT_CONFIG=$(CONFIG) $(UP) up --build -d --wait

health:
	$(DC) exec -T agent python cli.py health

seed:
	$(DC) exec -T agent python cli.py seed

test:
	@set -e; \
	export ADMIN_KEY=nimbus-fake-admin DOMAIN_WRITE_KEY=nimbus-fake-write PGPASSWORD=nimbus_fake_pg DOMAIN_PORT=; \
	export NIMBUS_TOKENS='{"alice":"fake-alice","anton":"fake-anton","olga":"fake-olga","boris":"fake-boris"}'; \
	trap '$(TEST_DC) down --volumes' EXIT; \
	$(TEST_DC) up --build -d --wait postgres domain; \
	$(TEST_DC) run --rm --build --no-deps -e MODEL_MODE=fake -e EMBED_MODE=fake -e MODEL_API_KEY= -e AGENT_CONFIG=baseline \
	$(if $(NIMBUS_TEST_RESULTS),-e NIMBUS_TEST_RESULTS="$(NIMBUS_TEST_RESULTS)") agent sh -ec '\
	uvicorn app:app --host 127.0.0.1 --port 8000 & \
	i=0; until python cli.py health >/dev/null 2>&1; do i=$$((i+1)); test $$i -lt 30; sleep 1; done; \
	python tools/validate_data.py; python -m unittest discover -s tests -v'

eval:
	@set -e; if [ -f .env ]; then set -a; . ./.env; set +a; fi; \
	AGENT_URL=$${AGENT_URL:-http://127.0.0.1:$${APP_PORT:-8000}} DOMAIN_URL=$${DOMAIN_URL:-http://127.0.0.1:$${DOMAIN_PORT:-8001}} \
	$(EVAL_PYTHON) -m eval.run --config $(CONFIG) --suite $(SUITE) --repeats $(REPEATS) \
	--restart-command '$(DC) restart agent' $(if $(OUTPUT),--output "$(OUTPUT)")

load:
	$(DC) exec -T agent python -m eval.load --config $(CONFIG) --concurrency $(CONCURRENCY) $(if $(OUTPUT),--output "$(OUTPUT)")

down:
	$(DC) --profile local-model down

clean:
	$(DC) --profile local-model down --volumes

release: test

release-real:
	@test "$(CONFIRM_REAL)" = 1 || { echo 'Run make release-real CONFIRM_REAL=1 CONFIG=candidate'; exit 2; }
	$(MAKE) eval CONFIG=$(CONFIG) SUITE=$(SUITE) REPEATS=$(REPEATS)
