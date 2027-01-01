-- Frozen copy of the first tasks.db schema (user_version 1). Never edit: it proves old files upgrade.
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'todo',
    priority TEXT NOT NULL DEFAULT 'normal',
    due_utc TEXT,
    due_tz TEXT,
    recurrence TEXT,
    snooze_until TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT 'ui',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    done_at TEXT
);
CREATE TABLE task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
INSERT INTO tasks (id, title, notes, status, priority, due_utc, due_tz, recurrence, tags, source, created_at, updated_at, done_at)
VALUES (1, 'Pay rent', 'bank app', 'todo', 'high', '2026-12-20T03:30:00+00:00', 'Asia/Kolkata', 'monthly', '["money"]', 'voice',
        '2026-12-01T10:00:00+00:00', '2026-12-01T10:00:00+00:00', NULL);
INSERT INTO tasks (id, title, notes, status, priority, due_utc, due_tz, recurrence, tags, source, created_at, updated_at, done_at)
VALUES (2, 'Old finished thing', '', 'done', 'normal', NULL, NULL, NULL, '[]', 'ui',
        '2026-11-01T10:00:00+00:00', '2026-11-02T10:00:00+00:00', '2026-11-02T10:00:00+00:00');
INSERT INTO task_events (task_id, at, kind, detail) VALUES (1, '2026-12-01T10:00:00+00:00', 'created', 'Pay rent');
PRAGMA user_version = 1;
