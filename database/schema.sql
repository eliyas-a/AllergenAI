CREATE TABLE IF NOT EXISTS synonyms (
    term      TEXT NOT NULL,
    canonical TEXT NOT NULL,
    language  TEXT NOT NULL DEFAULT 'en',
    PRIMARY KEY (term, canonical)
);

CREATE TABLE IF NOT EXISTS user_allergens (
    name      TEXT PRIMARY KEY,
    is_custom INTEGER NOT NULL DEFAULT 0
);

DELETE FROM synonyms WHERE canonical = 'nuts'