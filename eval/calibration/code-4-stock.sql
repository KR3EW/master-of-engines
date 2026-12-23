-- Stock levels per warehouse, with the articles that will run out within two weeks.
CREATE TABLE IF NOT EXISTS movement (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    article_id  INTEGER     NOT NULL REFERENCES article (id),
    warehouse   VARCHAR(16) NOT NULL,
    quantity    INTEGER     NOT NULL CHECK (quantity <> 0),
    booked_at   TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS movement_by_article ON movement (article_id, warehouse, booked_at);

WITH stock AS (
    SELECT article_id, warehouse, SUM(quantity) AS on_hand
    FROM movement
    GROUP BY article_id, warehouse
),
usage AS (
    SELECT article_id,
           warehouse,
           -SUM(quantity) / 28.0 AS per_day
    FROM movement
    WHERE quantity < 0
      AND booked_at >= CURRENT_DATE - INTERVAL '28 days'
    GROUP BY article_id, warehouse
)
SELECT a.number,
       a.name,
       s.warehouse,
       s.on_hand,
       ROUND(u.per_day, 1)              AS per_day,
       FLOOR(s.on_hand / u.per_day)     AS days_left,
       RANK() OVER (PARTITION BY s.warehouse ORDER BY s.on_hand / u.per_day) AS urgency
FROM stock s
JOIN usage u USING (article_id, warehouse)
JOIN article a ON a.id = s.article_id
WHERE u.per_day > 0
  AND s.on_hand / u.per_day < 14
ORDER BY s.warehouse, urgency
LIMIT 50;

UPDATE article
SET reorder_point = CEIL(1.2 * reorder_point)
WHERE id IN (SELECT article_id FROM usage WHERE per_day > reorder_point / 7.0);
