
from langchain_core.messages import HumanMessage, AIMessage
from ola_data_agent.utils.llm_pick import pick_llm
from ola_data_agent.models.schema import AgentSchema, JudgeSchema
import os
from ola_data_agent.utils.database import DatabaseUtil
from langgraph.graph import StateGraph, START, END

def curate_quest(state: AgentSchema) -> dict:
    """
    Curates the user question based on the messages and prompt context.

    Args:
        state (AgentSchema): The current state of the agent containing messages and prompt context.

    Returns:
        dict: Updated state fields with the curated question and message.
    """
    user_question = state.user_question
    llm = pick_llm("low")
    response = llm.invoke(f"Curate the following user question: '{user_question}'.")

    curated_text = response.text
    return {
        "curated_ques": curated_text,
        "messages": [HumanMessage(content=curated_text)],
    }

def prompt_query_context(state: AgentSchema) -> dict:

    curated_question = state.curated_ques

    conn_details = {
        "host": os.environ['host'],
        "port": os.environ['port'],
        "user": os.environ['user'],
        "password": os.environ['password'],
        "dbname": os.environ['database']
    }

    obj = DatabaseUtil(conn_details)

    schema_info = obj.schema_details("public")  # Fetch schema details for the 'public' schema

    # Constructing the prompt query for the agent to generate the SQL query
    prompt = f"""
    You are an SQL analyst agent. Your task is to convert the user's natural language 
    query into Postgres SQL query that can be executed on the database. You are provided 
    with the user's original query and the schema details of the database, including
    table names, column names, data types, and sample data for each table so that 
    you can understand the structure of the database and generate an accurate SQL query.
    Unless user explicitly asks for specific number of rows, always limit the output to 10 rows.
    Note - Just generate the SQL query without any explanation or additional text because
    this query will be executed directly on the database. So, the output should be SQL
    ready to be executed without any modifications.  
    
    User's Original Query: {curated_question}

    Database Schema Details:
    {schema_info}
    
    """    

    return {"prompt_query_context": prompt}


# Generate SQL Query Node
def generate_sql(state: AgentSchema) -> dict:

    prompt = state.prompt_query_context

    llm = pick_llm("medium")  # Pick the appropriate LLM based on the level of the question

    generated_sql_query = llm.invoke(prompt).text.strip()  # Generate the SQL query using the LLM
    if generated_sql_query.startswith("```"):
        generated_sql_query = generated_sql_query.removeprefix("```").strip()
        if (
            generated_sql_query.lower().startswith("sql")
            and generated_sql_query[3:4].isspace()
        ):
            generated_sql_query = generated_sql_query[3:].strip()
        if generated_sql_query.endswith("```"):
            generated_sql_query = generated_sql_query.removesuffix("```").strip()

    return {"generated_sql_query": generated_sql_query}
    

def is_safe_sql(state: AgentSchema) -> dict:

    sql_query = state.generated_sql_query
    llm = pick_llm("medium")
    llm_judge = llm.with_structured_output(JudgeSchema)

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
    result = llm_judge.invoke(prompt)
    response = result.model_dump() if isinstance(result, JudgeSchema) else result

    return {
        "is_safe": response["answer"],
        "comments": response["comments"],
    }


#cancelled sql query node
def canceled_sql(state: AgentSchema) -> dict:

    comments = state.comments

    final_answer = f"The generated SQL query was deemed unsafe to execute. The reason provided by the judge is: {comments}. Therefore, the SQL query will not be executed."

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
    }

#execute sql query node 
def execute_sql(state: AgentSchema) -> dict:

    sql_query = state.generated_sql_query

    conn_details = {
        "host": os.environ['host'],
        "port": os.environ['port'],
        "user": os.environ['user'],
        "password": os.environ['password'],
        "dbname": os.environ['database']
    }

    obj = DatabaseUtil(conn_details)

    execution_result = obj.execute_sql(sql_query)  # Execute the SQL query on the database

    return {
        "sql_query_execution_result": (
            execution_result if execution_result is not None else "Error executing SQL query."
        )
    }

#represent the final node 
def represent_final_answer(state: AgentSchema) -> dict:

    execution_result = state.sql_query_execution_result
    curated_question = state.curated_ques

    llm = pick_llm("low")

    prompt = f"""
    You are an SQL analyst agent. Your task is to provide a final answer to the user based on the
    execution result of the SQL query and the user's original question. The final answer should be
    concise, clear, and directly address the user's query. Avoid including any SQL code or technical
    details in the final answer. The final answer should be in a user-friendly format that is easy to
    understand. If the execution result is empty or does not provide a clear answer to the user's question, explain this in the final answer. \n
    Here is the execution result: {execution_result} \n
    Here is the user's original question: {curated_question}
    """

    llm_response = llm.invoke(prompt).text  # Get the final answer from the LLM

    return {
        "final_answer": llm_response,
        "messages": [AIMessage(content=llm_response)],
    }


sql_agent_graph = StateGraph(AgentSchema)

# Nodes
sql_agent_graph.add_node(curate_quest,name="curate_quest")
sql_agent_graph.add_node(prompt_query_context,name="prompt_query_context")
sql_agent_graph.add_node(generate_sql,name="generate_sql")
sql_agent_graph.add_node(is_safe_sql,name="is_safe_sql")
sql_agent_graph.add_node(canceled_sql,name="canceled_sql")
sql_agent_graph.add_node(execute_sql,name="execute_sql")
sql_agent_graph.add_node(represent_final_answer,name="represent_final_answer")

# Edges
sql_agent_graph.add_edge(START, "curate_quest")
sql_agent_graph.add_edge("curate_quest", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql")
sql_agent_graph.add_edge("generate_sql", "is_safe_sql")

# Codintional Edge Function
def is_safe_sql_edge(state: AgentSchema) -> str:
    is_safe = state.is_safe

    if is_safe.lower() == "yes":
        return "execute_sql"

    else :
        return "canceled_sql"

sql_agent_graph.add_conditional_edges("is_safe_sql", is_safe_sql_edge,
                                      {
                                          "execute_sql": "execute_sql",
                                          "canceled_sql": "canceled_sql"
                                      })

# sql_agent_graph.add_edge("is_safe_sql", "execute_sql")
# sql_agent_graph.add_edge("is_safe_sql", "canceled_sql")

sql_agent_graph.add_edge("canceled_sql", END)
sql_agent_graph.add_edge("execute_sql", "represent_final_answer")
sql_agent_graph.add_edge("represent_final_answer", END)

# Compile the Graph
sql_analyst = sql_agent_graph.compile()

if __name__ == "__main__":
    # Optional
    # from IPython.display import Image
    # img = Image(sql_analyst.get_graph().draw_mermaid_png())
    # with open("sql_analyst_graph.png", "wb") as f:
    #     f.write(img.data)

    input_schema = {
            "messages": [],
            "user_question": "What are the different types of Payment Methods we have in our database",
            "curated_ques": "",
            "prompt_query_context": "",
            "generated_sql_query": "",
            "is_safe": "No",
            "comments": "",
            "sql_query_execution_result": "",
            "final_answer": ""
        }

        # Execute the Graph
    sql_analyst_response = sql_analyst.invoke(input_schema)
    print(sql_analyst_response['messages'])  # Print the final output of the graph execution
    print("********************************")
    print(sql_analyst_response['generated_sql_query'])  # Print the generated SQL query
    print("********************************")
    print(sql_analyst_response['sql_query_execution_result'])  # Print the result of executing the SQL query
    print("********************************")
    print(sql_analyst_response['prompt_query_context'])  # Print the prompt query context