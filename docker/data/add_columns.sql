ALTER TABLE tasks ADD COLUMN dev_hours FLOAT;
ALTER TABLE tasks ADD COLUMN dev_days FLOAT;
ALTER TABLE tasks ADD COLUMN work_time_hours FLOAT;
ALTER TABLE tasks ADD COLUMN ttm_hours FLOAT;
ALTER TABLE tasks ADD COLUMN ttm_minutes FLOAT;
ALTER TABLE tasks ADD COLUMN day_of_week INT;
ALTER TABLE tasks ADD COLUMN hour_created INT;
ALTER TABLE tasks ADD COLUMN month_created INT;
ALTER TABLE tasks ADD COLUMN time_class VARCHAR(20);

UPDATE tasks SET 
    dev_hours = dev_time_min / 60.0,
    dev_days = dev_time_min / 1440.0,
    work_time_hours = status_in_progress / 60.0,
    ttm_hours = EXTRACT(EPOCH FROM (updated_at - created_at)) / 3600.0,
    ttm_minutes = EXTRACT(EPOCH FROM (updated_at - created_at)) / 60.0,
    day_of_week = EXTRACT(DOW FROM created_at),
    hour_created = EXTRACT(HOUR FROM created_at),
    month_created = EXTRACT(MONTH FROM created_at)
WHERE updated_at IS NOT NULL AND created_at IS NOT NULL AND updated_at > created_at;

UPDATE tasks SET time_class = CASE 
    WHEN dev_days < 1 THEN 'fast'
    WHEN dev_days <= 10 THEN 'medium'
    ELSE 'slow'
END WHERE dev_days IS NOT NULL AND dev_days > 0;
