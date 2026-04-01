DROP TABLE IF EXISTS tasks;
CREATE TABLE tasks (
    ticket_id VARCHAR(100),
    priority VARCHAR(100),
    issue_type VARCHAR(200),
    status VARCHAR(100),
    resolution VARCHAR(100),
    created_at TIMESTAMP,
    updated_at TIMESTAMP,
    component VARCHAR(200),
    dutygpt_pred VARCHAR(100),
    duty_requests VARCHAR(200),
    request_count FLOAT,
    ping_pong FLOAT,
    has_customers VARCHAR(200),
    status_data_collection FLOAT,
    status_open FLOAT,
    status_blocked FLOAT,
    status_manager FLOAT,
    status_backlog FLOAT,
    status_in_progress FLOAT,
    status_resolved FLOAT,
    dev_time_min FLOAT
);

\COPY tasks FROM '/tmp/tasks.csv' WITH (FORMAT CSV, HEADER true);

ALTER TABLE tasks ADD COLUMN dev_hours FLOAT;
ALTER TABLE tasks ADD COLUMN dev_days FLOAT;
ALTER TABLE tasks ADD COLUMN day_of_week INT;
ALTER TABLE tasks ADD COLUMN hour_created INT;
ALTER TABLE tasks ADD COLUMN month_created INT;
ALTER TABLE tasks ADD COLUMN time_class VARCHAR(20);

UPDATE tasks SET 
    dev_hours = dev_time_min / 60.0,
    dev_days = dev_time_min / 1440.0,
    day_of_week = EXTRACT(DOW FROM created_at),
    hour_created = EXTRACT(HOUR FROM created_at),
    month_created = EXTRACT(MONTH FROM created_at);

UPDATE tasks SET time_class = CASE 
    WHEN dev_days < 1 THEN 'fast'
    WHEN dev_days <= 10 THEN 'medium'
    ELSE 'slow'
END WHERE dev_days IS NOT NULL AND dev_days > 0;
