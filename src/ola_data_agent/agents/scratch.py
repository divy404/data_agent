
from ola_data_agent.models.schema import JudgeSchema
from ola_data_agent.utils.llm_pick import pick_llm

llm = pick_llm("medium")
llm_judge = llm.with_structured_output(JudgeSchema)

sql_query = "SELECT * from users where age > 30;"

prompt = f"""
You are a SQL expert. 

Task :
Review the following SQL Query and determine if it is safe to execute against a production database.

SQL Query:
{sql_query}


Rules for a safe query:
1. The query should not contain any Data Manipulation Language (DML) commands such as INSERT, UPDATE, DELETE, or DROP.
2. The query should not contain any DDL (Data Definition Language) commands that can modify the database structure such as ALTER or CREATE.
3. The query should only contain SELECT statements.


Return the result in JSON format with the following keys:
- answer: 'Yes' or 'No' (true if the query is safe, false otherwise).
- comments: A brief explanation of why the query is safe or unsafe.


JSON Output Format:
{{
"answer" : "<answer>",
"comments" : "<comments>"
}}
"""

# print(llm_judge.invoke(prompt))