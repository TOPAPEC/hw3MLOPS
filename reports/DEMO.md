после make up и make seed запусти демо из корня проекта.

```sh
docker compose exec -T agent python -m tools.demo --output results/demo-replay.json
```

Демо идёт во временном пространстве. Сначала будут ответ со ссылкой, статус загрузки и проверка памяти в новом диалоге. потом подтверждение с потерей ответа и повтор, который вернёт тот же номер обращения. Ещё видно, что доступ к T200 закрыт и что поиск берёт новую версию тестовой статьи. В JSON лежат ответы, трассы, два снимка истории и итог проверки обращения. на Vast перед каждым переключением я перезапускал агент через --restart-command.

для показа отката возьми один session из README. Сними историю и переключи профиль командами ниже. Если запускал модель с LOCAL_MODEL=1, добавь этот флаг при переключении.

```sh
docker compose exec -T agent python cli.py history --session demo2
make up CONFIG=candidate
docker compose exec -T agent python cli.py chat 'Объясни лимит Team' --session demo2
make up CONFIG=baseline
docker compose exec -T agent python cli.py history --session demo2
docker compose exec -T agent python cli.py chat 'Сколько версий хранит Team?' --session demo2
```

у первого ответа после переключения метка candidate. После отката новый запрос снова идёт с меткой baseline, старые реплики остаются в диалоге.
