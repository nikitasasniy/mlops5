#!/bin/bash
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres <<-SQL
  CREATE DATABASE airflow OWNER "$POSTGRES_USER";
  CREATE DATABASE mlflow OWNER "$POSTGRES_USER";
SQL
