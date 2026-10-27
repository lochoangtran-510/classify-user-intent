"""Initialize only the dedicated Airflow metadata database and local administrator."""
import json
import os
import subprocess

subprocess.run(["airflow", "db", "migrate"], check=True)
users = json.loads(subprocess.run(["airflow", "users", "list", "--output", "json"], capture_output=True, text=True, check=True).stdout)
if not any(user["username"] == "luma-admin" for user in users):
    subprocess.run(["airflow", "users", "create", "--username", "luma-admin", "--firstname", "Luma",
                    "--lastname", "Local", "--role", "Admin", "--email", "local@example.invalid",
                    "--password", os.environ["AIRFLOW_ADMIN_PASSWORD"]], check=True)
