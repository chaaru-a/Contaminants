-- Run this SQL in your Supabase SQL Editor to create the prediction logs table
CREATE TABLE IF NOT EXISTS public.predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    upload_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    total_samples INTEGER NOT NULL,
    contaminated_count INTEGER NOT NULL,
    not_contaminated_count INTEGER NOT NULL,
    results JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
