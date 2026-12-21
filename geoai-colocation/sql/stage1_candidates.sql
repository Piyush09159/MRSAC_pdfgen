-- Stage 1: spatially valid (school, nursery) candidate pairs within :radius metres,
-- excluding pairs whose sight-line crosses a major road / waterway.
-- Placeholders :srid / :radius are substituted by Python; %(classes)s is a bound array.
-- Prereq: CREATE INDEX ON raw_schools USING GIST (geom); same for raw_nurseries, osm_roads_waterways.
WITH school_utm AS (
    SELECT school_id, school_name, ST_Transform(geom, :srid) AS geom_m FROM raw_schools
),
nursery_utm AS (
    SELECT nursery_id, nursery_name, ST_Transform(geom, :srid) AS geom_m FROM raw_nurseries
),
candidate_pairs AS (
    SELECT s.school_id, s.school_name, n.nursery_id, n.nursery_name,
           ST_Distance(s.geom_m, n.geom_m)  AS straight_dist_m,
           ST_MakeLine(s.geom_m, n.geom_m)  AS sightline
    FROM school_utm s
    JOIN nursery_utm n ON ST_DWithin(s.geom_m, n.geom_m, :radius)
)
SELECT cp.school_id, cp.school_name, cp.nursery_id, cp.nursery_name, cp.straight_dist_m
FROM candidate_pairs cp
WHERE NOT EXISTS (
    SELECT 1 FROM osm_roads_waterways r
    WHERE r.highway_class = ANY(%(classes)s)
      AND ST_Intersects(cp.sightline, ST_Transform(r.geom, :srid))
);
