CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE IF NOT EXISTS raw_schools   (school_id  text PRIMARY KEY, school_name  text, geom geometry(Point,4326));
CREATE TABLE IF NOT EXISTS raw_nurseries (nursery_id text PRIMARY KEY, nursery_name text, geom geometry(Point,4326));
CREATE TABLE IF NOT EXISTS osm_roads_waterways (id bigserial PRIMARY KEY, highway_class text, geom geometry(LineString,4326));
CREATE INDEX IF NOT EXISTS raw_schools_gix   ON raw_schools   USING GIST (geom);
CREATE INDEX IF NOT EXISTS raw_nurseries_gix ON raw_nurseries USING GIST (geom);
CREATE INDEX IF NOT EXISTS roads_gix         ON osm_roads_waterways USING GIST (geom);
-- Note: for fast ST_DWithin on transformed geometries, consider storing a UTM copy
-- (geom_m) with its own GIST index instead of transforming on the fly.
