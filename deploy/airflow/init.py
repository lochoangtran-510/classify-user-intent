"""Initialize only the dedicated Airflow metadata database and local administrator."""
import json
import os
import subprocess


def cli(*args):
    result = subprocess.run(["airflow", *args], capture_output=True, text=True, check=False)
    if result.returncode:
        # CalledProcessError includes argv, which may contain the administrator password.
        raise RuntimeError("Airflow initialization command failed: " + args[0])
    return result.stdout


def users_json(output):
    # Airflow 3 may emit startup warnings on stdout before its JSON document.
    for index in range(len(output)):
        if output[index] != "[" or (index and output[index - 1] != "\n"):
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(row, dict) and "username" in row for row in value):
            return value
    raise ValueError("Airflow users response contains no valid JSON user list")


def main():
    cli("db", "migrate")
    users = users_json(cli("users", "list", "--output", "json"))
    if not any(user["username"] == "luma-admin" for user in users):
        cli("users", "create", "--username", "luma-admin", "--firstname", "Luma",
            "--lastname", "Operator", "--role", "Admin", "--email", "local@example.invalid",
            "--password", os.environ["AIRFLOW_ADMIN_PASSWORD"])


if __name__ == "__main__":
    main()
