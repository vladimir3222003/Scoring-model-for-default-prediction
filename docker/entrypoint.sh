#!/bin/sh
set -eu

if [ "${DVC_PULL_ON_START:-false}" = "true" ]; then
    echo "DVC_PULL_ON_START=true: проверяю настройки DVC remote..."

    if ! REMOTES="$(dvc remote list 2>&1)"; then
        echo "ОШИБКА: не удалось получить список DVC remotes:" >&2
        echo "$REMOTES" >&2
        exit 1
    fi

    if [ -z "$REMOTES" ]; then
        echo "ОШИБКА: DVC_PULL_ON_START=true, но DVC remote не настроен." >&2
        echo "Настройте remote в .dvc/config (секция [remote \"...\"]) или смонтируйте конфиг с remote." >&2
        echo "Для запуска с моделью из образа установите DVC_PULL_ON_START=false." >&2
        exit 1
    fi

    # В контейнере нет .git, а в репозитории включён autostage=true.
    # config.local действует только внутри контейнера и не меняет .dvc/config.
    dvc config --local core.no_scm true >/dev/null
    dvc config --local core.analytics false >/dev/null

    if [ -n "${DVC_REMOTE_NAME:-}" ]; then
        if ! printf '%s\n' "$REMOTES" | awk '{print $1}' | grep -Fxq "$DVC_REMOTE_NAME"; then
            echo "ОШИБКА: DVC remote '$DVC_REMOTE_NAME' не найден среди настроенных:" >&2
            echo "$REMOTES" >&2
            exit 1
        fi
        echo "Выполняю dvc pull -r $DVC_REMOTE_NAME..."
        dvc pull -r "$DVC_REMOTE_NAME"
    else
        DEFAULT_REMOTE="$(dvc config core.remote 2>/dev/null || true)"
        if [ -z "$DEFAULT_REMOTE" ]; then
            echo "ОШИБКА: DVC remotes настроены, но default remote не задан (core.remote пуст)." >&2
            echo "Задайте переменную DVC_REMOTE_NAME=<имя> или default remote в конфиге." >&2
            echo "$REMOTES" >&2
            exit 1
        fi
        echo "Выполняю dvc pull (default remote: $DEFAULT_REMOTE)..."
        dvc pull
    fi
fi

exec uvicorn pd_model.api.app:app --host 0.0.0.0 --port 8000
