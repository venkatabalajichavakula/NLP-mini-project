# ExplainMyData - AI Data Analyst

ExplainMyData is a Streamlit application that allows you to upload Excel or CSV data and chat directly with it using an AI Data Analyst via the Gemini API and LangChain. It uses Polars under the hood for blazing-fast data parsing and extraction.

## Features

- **Fast Uploads:** Read CSV and XLSX files using Polars.
- **Automated Metadata Extraction:** Contextual reading of data without uploading the full dataset to the LLM.
- **LLM Reasoning (ReAct):** Capable of autonomously writing Python scripts in its own sandbox to extract answers.
- **Data Visualizations:** Dynamic Plotly chart generation.

## Installation & Setup

1. Install Python 3.9+
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Google API Key:
   Open the `.env` file in the root folder and add your Gemini API Key:
   ```env
   GOOGLE_API_KEY="your_actual_key_here"
   ```
   _(You can grab one from [Google AI Studio](https://aistudio.google.com/))_

## Running the App

Run the following command in your terminal to start the Streamlit server:

```bash
streamlit run app.py
```

This will open up `http://localhost:8501` in your browser. From there you can upload your CSV/Excel files and ask queries like:

- "Can you describe the dataset anomalies?"
- "Plot a bar chart of the highest sales by region."
- "What are the key correlations affecting XYZ?"
