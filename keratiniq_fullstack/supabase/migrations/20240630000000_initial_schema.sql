-- KeratinIQ initial schema (matches SQLAlchemy models in backend/app/models/)
-- Tables are also created automatically on API startup via init_db().
-- Run this in Supabase SQL Editor if you prefer explicit migrations.

CREATE TABLE IF NOT EXISTS users (
    id VARCHAR PRIMARY KEY,
    email VARCHAR NOT NULL UNIQUE,
    hashed_password VARCHAR NOT NULL,
    full_name VARCHAR,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_users_email ON users (email);

CREATE TABLE IF NOT EXISTS scans (
    id VARCHAR PRIMARY KEY,
    user_id VARCHAR NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    predicted_class VARCHAR NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    risk VARCHAR NOT NULL,
    keratin_score DOUBLE PRECISION,
    probabilities TEXT,
    recommendation TEXT,
    keratin TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_scans_user_id ON scans (user_id);
CREATE INDEX IF NOT EXISTS ix_scans_created_at ON scans (created_at);
