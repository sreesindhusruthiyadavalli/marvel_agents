-- Supabase schema for persistent app feedback.
--
-- Run this in the Supabase SQL editor, then set:
--   FEEDBACK_BACKEND = "supabase"
--   SUPABASE_URL = "https://your-project.supabase.co"
--   SUPABASE_KEY = "<service-role key or an anon key covered by the policy below>"
--   SUPABASE_FEEDBACK_TABLE = "feedback"

create table if not exists public.feedback (
  id bigint generated always as identity primary key,
  timestamp timestamptz not null default now(),
  mode text not null,
  question text not null,
  answer text not null default '',
  rating text not null,
  comment text not null default '',
  metadata jsonb not null default '{}'::jsonb
);

alter table public.feedback enable row level security;

-- The service-role key bypasses RLS, so no policy is required for server-side
-- writes. For an anon key, allow inserts only (no reads) from the client:
drop policy if exists "feedback insert" on public.feedback;
create policy "feedback insert"
  on public.feedback
  for insert
  to anon
  with check (true);
