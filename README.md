# memory-mcp

Локальная база технических знаний для AI-агентов (Claude Code, VSCodium и любые MCP-клиенты), общая для нескольких компьютеров.

Знания хранятся в Markdown в вашем приватном git-репозитории. Поиск идёт локально: SQLite FTS5 плюс эмбеддинги
EmbeddingGemma 2 (ONNX INT8, CPU, ~330 МБ, GPU не занимает).

## Установка

Нужны Linux с systemd --user, [uv](https://docs.astral.sh/uv/) и, для синхронизации через GitHub, залогиненный `gh`.

```
uv tool install git+https://github.com/PRISSET/memory-mcp
mem install
```

`mem install` скачивает модель эмбеддингов, создаёт приватный репозиторий `<ваш gh login>/ml-knowledge` (если его ещё
нет) и клонирует его. Затем включает systemd-сокет (сервер стартует по первому запросу на `127.0.0.1:7377`) и
подключает MCP-сервер `memory` к Claude Code и VSCodium.

Опции: `--repo owner/name` или git URL, `--local` (без GitHub), `--watch codium` (сервер выключается, когда процесс
закрыт), `--no-hook`, `--no-claude-md`. Настройки сохраняются в `~/.config/memory-mcp/config.env`.

На втором компьютере те же две команды: он подключится к тому же репозиторию.

Удаление: `mem uninstall` (репозиторий знаний и индекс остаются).

## Как это работает

- Один документ = один файл `knowledge/<категория>/<slug>-<id>.md` с YAML: постоянный UUID, aliases, tags, kind,
  status, confidence, supersedes.
- Связи, claims и вердикты лежат в `relations/*.jsonl`. Эти файлы только дописываются и сливаются в git как union.
- Индекс `~/.local/share/memory-mcp/knowledge.db` — производные данные, `mem rebuild` строит его заново.
- Поиск: aliases + BM25 + векторы по чанкам, объединение через Reciprocal Rank Fusion.
- Дубли: точные (SHA-256) отклоняются; почти точные (cosine ≥ 0.97 и те же числа) отклоняются без `force`;
  похожие получают связь на проверку.
- Противоречия: агент передаёт claims (subject, predicate, value, conditions), сервер находит расходящиеся пары,
  агент записывает вердикт. Отдельная LLM не нужна.
- Синхронизация в фоне, без участия агента. Пока агент работает, раз в 5 с выполняется `git ls-remote` (один
  маленький запрос). Fetch, merge и переиндексация запускаются только когда на remote что-то изменилось. Push идёт
  через ~2 с после записи. Без активности проверка раз в 5 минут, при недоступном remote — раз в минуту.
  Сервер работает с nice 10 и ionice idle.
- Merge трёхсторонний, без force. Если один документ правили на двух машинах, локальная версия сохраняется
  в `reports/conflicts/` и ждёт решения.
- Хук Claude Code добавляет к промпту подходящие документы и короткое напоминание сохранять новые факты самому.
- Файлы знаний никогда не удаляются автоматически: только архив и `superseded`.

## MCP

Tools: `knowledge_search`, `knowledge_get`, `knowledge_add`, `knowledge_update`, `knowledge_archive`,
`knowledge_sync`, `knowledge_related`, `knowledge_link`, `knowledge_duplicates`, `knowledge_claims`,
`knowledge_conflicts`, `knowledge_resolve`, `knowledge_explain`, `knowledge_feedback`, `knowledge_health`.

Resources: `knowledge://manifest`, `knowledge://categories`, `knowledge://system-status`, `knowledge://model-registry`.

## CLI

```
mem s какой rank для LoRA          поиск (-c категория, -k тип, -p проект)
mem add "Заголовок" "текст" -c lora/training -k result -a "rank, network_dim"
mem show <id> | mem edit <id> | mem archive <id> --by <новый id>
mem dups | mem conflicts | mem resolve <pair> <verdict>
mem sync | mem health | mem rebuild | mem ui
```

## Разработка

```
uv sync
uv run pytest
```

Все параметры задаются переменными `MEM_*` или в config.env, список — в `src/memory_mcp/config.py`.
