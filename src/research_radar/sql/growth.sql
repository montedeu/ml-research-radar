-- Entities that rise, appear or fade between two adjacent windows of equal length.
-- The conditions are in docs/growth-query.md, the reasons in docs/adr/0004.

-- 1. The papers that count: in the slice, finished by this run, dated inside either window.
WITH window_papers AS (
    SELECT p.arxiv_id,
           p.first_version_date > %(as_of)s::date - %(window_days)s::integer AS in_last
      FROM paper p
      JOIN paper_category c ON c.arxiv_id = p.arxiv_id AND c.category = %(category)s
      JOIN paper_extraction x ON x.arxiv_id = p.arxiv_id AND x.run_id = %(run_id)s
     WHERE p.first_version_date <= %(as_of)s::date
       AND p.first_version_date > %(as_of)s::date - 2 * %(window_days)s::integer
),

-- 2. How many papers each window has: the denominators, one row for the whole query.
totals AS (
    SELECT count(*) FILTER (WHERE in_last) AS papers_last,
           count(*) FILTER (WHERE NOT in_last) AS papers_previous
      FROM window_papers
),

-- 3. How many of them mention each entity: the numerators, one row per entity.
mentions AS (
    SELECT e.canonical_name,
           e.entity_type,
           count(*) FILTER (WHERE w.in_last) AS mentions_last,
           count(*) FILTER (WHERE NOT w.in_last) AS mentions_previous
      FROM paper_entity e
      JOIN window_papers w ON w.arxiv_id = e.arxiv_id
     WHERE e.run_id = %(run_id)s
     GROUP BY e.canonical_name, e.entity_type
),

-- 4. Shares, and the ratio of the shares.
shares AS (
    SELECT m.*,
           t.*,
           m.mentions_last::float8 / t.papers_last AS share_last,
           m.mentions_previous::float8 / t.papers_previous AS share_previous,
           -- share_last / share_previous written as one division: dividing two rounded shares
           -- can give two entities with the same ratio different last digits, and then the
           -- order would not fall back to the name. NULLIF makes the ratio NULL, not an
           -- error, for an entity the previous window does not have.
           (m.mentions_last * t.papers_previous)::float8
               / NULLIF(m.mentions_previous * t.papers_last, 0) AS ratio
      FROM mentions m
     CROSS JOIN totals t
),

-- 5. The kind. CASE takes the first branch that holds, so an entity that is new is never
--    called rising; one that fits no branch gets NULL and is left out below.
kinds AS (
    SELECT s.*,
           CASE
               WHEN mentions_last >= %(min_mentions)s
                    AND mentions_previous < %(new_max_previous)s THEN 'new'
               WHEN mentions_last >= %(min_mentions)s
                    AND share_last > share_previous THEN 'rising'
               WHEN mentions_previous >= %(min_mentions)s
                    AND share_last < share_previous THEN 'fading'
           END AS kind
      FROM shares s
)

SELECT canonical_name,
       entity_type,
       kind,
       mentions_last,
       mentions_previous,
       papers_last,
       papers_previous,
       share_last,
       share_previous,
       ratio
  FROM kinds
 WHERE kind IS NOT NULL
 ORDER BY CASE kind WHEN 'rising' THEN 1 WHEN 'new' THEN 2 ELSE 3 END,
          -- Each key is NULL, so equal, for the rows of the other kinds.
          CASE WHEN kind = 'rising' THEN ratio END DESC,
          CASE WHEN kind = 'new' THEN mentions_last END DESC,
          CASE WHEN kind = 'fading' THEN ratio END,
          canonical_name COLLATE "C",
          entity_type;
