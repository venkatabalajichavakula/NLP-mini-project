import streamlit as st
import os
from dotenv import load_dotenv
from data_engine import load_file, get_data_context
from agent_logic import create_agent

# Load env variables (for GOOGLE_API_KEY)
load_dotenv()

st.set_page_config(page_title="ExplainMyData", layout="wide")

st.title("📊 ExplainMyData - AI Data Analyst")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for file upload and settings
with st.sidebar:
    st.header("1. Setup")
    api_key_status = "✅ Configured" if os.getenv("GOOGLE_API_KEY") and os.getenv("GOOGLE_API_KEY") != "your_api_key_here" else "❌ Missing (Set in .env)"
    st.write(f"Google API Key: {api_key_status}")
    
    st.header("2. Upload Data")
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

# Process File Upload
if uploaded_file is not None:
    # Check if we need to process or re-process the file
    if "uploaded_filename" not in st.session_state or st.session_state.uploaded_filename != uploaded_file.name:
        try:
            with st.spinner("Processing data with Polars..."):
                df = load_file(uploaded_file, uploaded_file.name)
                df_metadata = get_data_context(df)
                
                # We store them in session_state, but we mainly need df and metadata for the agent
                st.session_state.df = df
                st.session_state.df_metadata = df_metadata
                st.session_state.uploaded_filename = uploaded_file.name
                
                # Initialize the AgentBrain
                agent, python_tool = create_agent(df, df_metadata)
                st.session_state.agent = agent
                st.session_state.python_tool = python_tool
                
                # Reset chat on new file
                st.session_state.messages = []
                st.sidebar.success(f"Loaded {uploaded_file.name} successfully!")
                
                with st.sidebar.expander("Data Preview", expanded=False):
                    st.dataframe(df.head(10).to_pandas())
        except Exception as e:
            st.sidebar.error(f"Error reading file: {e}")

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "fig" in msg and msg["fig"] is not None:
            st.plotly_chart(msg["fig"], use_container_width=True)

# Chat Input Interface
if prompt := st.chat_input("Ask for insights, trends, or to plot something..."):
    if "agent" not in st.session_state:
        st.error("Please upload a dataset in the sidebar first.")
    elif not os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY") == "your_api_key_here":
        st.error("Please add your Gemini API key to the `.env` file.")
    else:
        # User message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant thinking and responding
        with st.chat_message("assistant"):
            st_callback = st.empty()
            with st.spinner("Analyzing your data and writing Python code..."):
                try:
                    # Clear out any past 'fig' variable from locals so it doesn't leak into this turn
                    st.session_state.python_tool.locals.pop("fig", None)
                    
                    # Run the agent
                    response = st.session_state.agent.invoke({"input": prompt})
                    response_text = response.get("output", str(response))
                    
                    st.markdown(response_text)
                    
                    # Check if a plotly figure was assigned to the 'fig' variable in the python environment
                    generated_fig = st.session_state.python_tool.locals.get("fig")
                    
                    if generated_fig is not None:
                        st.plotly_chart(generated_fig, use_container_width=True)
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response_text, 
                            "fig": generated_fig
                        })
                    else:
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response_text
                        })

                except Exception as e:
                    error_msg = f"Oops! I ran into an error running the analysis: `{e}`"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})