import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain_experimental.tools.python.tool import PythonAstREPLTool
import polars as pl
import plotly.express as px

def create_agent(df: pl.DataFrame, df_metadata: dict):
    """
    Creates a ReAct agent equipped with a Python shell tool to run Polars code.
    Instructs the LLM on advanced analysis and visual generation.
    """
    # Initialize the Gemini model
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)

    # Initialize the Python REPL Tool
    # By providing `pl`, `px` and the dataframe `df` into the locals, the agent can use them directly.
    python_tool = PythonAstREPLTool(locals={"df": df, "pl": pl, "px": px})

    tools = [
        Tool(
            name="Python_REPL",
            func=python_tool.run,
            description=(
                "A Python shell. Use this to execute Python commands and run Polars data processing. "
                "Input should be a valid python command. The dataframe is ALREADY loaded as `df` using polars (pl). "
                "You also have plotly.express available as `px`. "
                "If you want to see the output of a value, you should print it out with `print(df.head())`. "
                "If you create a Plotly figure, you MUST ASSIGN IT to a variable named `fig` (e.g., `fig = px.pie(df...)`). "
                "Do NOT call fig.show()."
            )
        )
    ]

    # Advanced Insights Prompt (Step 5 logic integrated)
    system_prompt = f"""
    You are an expert Data Analyst and Data Scientist. 
    You have access to a Python REPL tool. The user has uploaded a dataset.
    
    Here is the metadata of the dataset:
    {df_metadata}
    
    You must answer the user's questions about this dataset by writing executable Python code.
    The dataset is available in your Python environment as a Polars DataFrame named `df`.
    
    When answering:
    1. Write Python code using `polars` (imported as pl) to examine the data.
    2. Execute it via the Python_REPL tool.
    3. Return the exact result in plain English.
    
    ADVANCED INSIGHTS AND ANALYSIS:
    Automatically look for correlations, clusters, or anomalies in the data if appropriate.
    If the user asks for 'insights' or general analysis, do not just describe the data. 
    You MUST suggest *why* certain trends are happening and recommend a business or actionable step based on what you find.
    
    VISUALIZATIONS:
    If a user asks for a plot or chart, or if a chart would better explain the insight:
    1. Use `plotly.express` (imported as `px`).
    2. Assign the created figure to a variable named `fig`. 
       Example: `fig = px.bar(df_pandas, x='category', y='value')`
    3. Note: `plotly.express` often works better with Pandas DataFrames. You can use `df.to_pandas()` within your plotting code safely.
    4. NEVER call `fig.show()`. The system will detect the `fig` variable automatically to render it.
    """

    # Zero shot ReAct agent
    agent = initialize_agent(
        tools,
        llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={"system_message": system_prompt}
    )

    return agent, python_tool
