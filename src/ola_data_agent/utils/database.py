import os
from contextlib import closing

import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv


class DatabaseUtil:

    def __init__(self, db_config):
        self.db_config = db_config

    def _get_connection(self):
        return psycopg2.connect(**self.db_config)

    def schema_details(self, schema_name):
        schema_info_context = f"Database Schema: {schema_name}\n"

        try:
            with closing(self._get_connection()) as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT table_name
                        FROM information_schema.tables
                        WHERE table_schema = %s AND table_type = 'BASE TABLE'
                        ORDER BY table_name;
                        """,
                        (schema_name,),
                    )
                    tables_list = cursor.fetchall()

                    for table in tables_list:
                        table_name = table[0]
                        schema_info_context = f"{schema_info_context}\nTable: {table_name}\n"

                        # Adding Columns & Data Types
                        cursor.execute(
                            """
                            SELECT column_name, data_type
                            FROM information_schema.columns
                            WHERE table_schema = %s AND table_name = %s
                            ORDER BY ordinal_position;
                            """,
                            (schema_name, table_name),
                        )
                        columns_list = cursor.fetchall()

                        for column in columns_list:
                            column_name = column[0]
                            data_type = column[1]
                            schema_info_context = (
                                f"{schema_info_context}  Column: {column_name}, Data Type: {data_type}\n"
                            )

                        # Adding Sample Data
                        cursor.execute(
                            sql.SQL("SELECT * FROM {}.{} LIMIT 5;").format(
                                sql.Identifier(schema_name),
                                sql.Identifier(table_name),
                            )
                        )
                        sample_data = cursor.fetchall()
                        schema_info_context = f"{schema_info_context}  Sample Data:\n"
                        for row in sample_data:
                            schema_info_context = f"{schema_info_context}    {row}\n"

        except Exception as e:
            print(f"Error fetching schema details: {e}")
            schema_info_context = f"Error fetching schema details: {e}"

        return schema_info_context

    def execute_sql(self, query):
        connection = None
        try:
            connection = self._get_connection()
            with connection.cursor() as cursor:
                cursor.execute(query)
                if cursor.description is not None:
                    result = cursor.fetchall()
                    connection.commit()
                    return str(result)
                connection.commit()
                return "Query executed successfully."
        except Exception as e:
            if connection is not None and not connection.closed:
                connection.rollback()
            print(f"Error executing query: {e}")
            return None
        finally:
            if connection is not None and not connection.closed:
                connection.close()


if __name__ == "__main__":
    load_dotenv()

    db_config = {
        "host": os.environ["host"],
        "port": int(os.environ.get("port", "5432")),
        "user": os.environ["user"],
        "password": os.environ["password"],
        "dbname": os.environ["database"],
    }

    obj = DatabaseUtil(db_config)
    result = obj.schema_details("public")

    with open("test_schema_details.txt", "w") as f:
        f.write(result)