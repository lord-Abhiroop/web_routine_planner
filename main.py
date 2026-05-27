import os
import json
import pandas as pd
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
import streamlit as st

st.set_page_config(
    page_title="AI Routine Planner",
    page_icon="⚡",
    layout="centered"
)

load_dotenv()

@st.cache_resource
def init_groq_client():
    return OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY")
    )

try:
    client = init_groq_client()
except Exception:
    st.error("Authentication Error: Ensure your GROQ_API_KEY is properly initialized inside the environment.")

ACTIVE_MODEL = "llama-3.3-70b-versatile"

class Task_details(BaseModel):
    activity: str = Field(description="the name of the task")
    duration_minutes: int = Field(description="the duration of the task in minutes")
    preferred_time: str = Field(description="the preferred time for the task in 24-hour format (e.g., '14:00')")
    priority: int = Field(description="the priority of the task, with 1 being the highest priority")

class Tasklist(BaseModel):
    tasks: list[Task_details] = Field(description="a list of tasks to be scheduled")

tools = [
    {
        "type": "function",
        "function": {
            "name": "extract_and_log_tasks",
            "description": "Extracts unstructured tasks, durations, and preferences from the user's text and formats them into a clean task list array.",
            "parameters": Tasklist.model_json_schema()
        }
    }
]  

SYSTEM_INSTRUCTIONS = {
    "role": "system", 
    "content": (
        "You are a precise timeline scheduling assistant. Your job is to extract tasks and calculate their "
        "exact starting times in 24-hour format (e.g., '07:00').\n\n"
        "CRITICAL TIME-CHAINING RULES:\n"
        "1. Look for the very first explicit time mentioned by the user (e.g., '6:00 AM' -> '06:00') to use as your anchor.\n"
        "2. For every subsequent task where an explicit time is NOT given, you MUST calculate its 'preferred_time' "
        "by taking the previous task's start time and adding its duration.\n"
        "3. Example: If Task 1 starts at 06:00 and lasts 60 minutes, Task 2 MUST be assigned a 'preferred_time' of '07:00'. "
        "If Task 2 lasts 45 minutes, Task 3 MUST start at '07:45'.\n"
        "4. Never leave 'preferred_time' as blank or null if you can chain it chronologically from the anchor."
    )
}

st.title("⚡ Dynamic AI Routine Planner")
st.write("Type out your chaotic schedule ideas below, and watch Groq execute chronological timeline mathematics instantly.")

user_input = st.text_area(
    label="Describe your day's target list elements:",
    placeholder="e.g., 6:00 AM 60 mins HIIT workout, next 45 mins flute practice, then 3 hours deep work physics problem sets...",
    height=150
)

if st.button("Generate My Schedule Grid", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter some task parameters before executing.")
    else:
        messages = [
            SYSTEM_INSTRUCTIONS,
            {"role": "user", "content": user_input}
        ]
        
        with st.spinner("Compiling structural schema transformations through Groq LPUs..."):
            try:
                completions = client.chat.completions.create(
                    model=ACTIVE_MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice={"type": "function", "function": {"name": "extract_and_log_tasks"}}
                )
                
                assistant_message = completions.choices[0].message
                
                if assistant_message.tool_calls:
                    args = assistant_message.tool_calls[0].function.arguments
                    clean_dict = json.loads(args)
                    task_list = clean_dict.get("tasks", [])
                    
                    df = pd.DataFrame(task_list)
                    
                    if not df.empty:
                        df = df[["activity", "duration_minutes", "preferred_time", "priority"]]
                        
                        st.success("🎯 Chronological Timeline Pipeline Locked In!")
                        st.dataframe(
                            df, 
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info("The AI completed processing but found no explicit task metrics within the text parameter windows.")
                else:
                    st.write("Response:", assistant_message.content)
                    
            except Exception as e:
                st.error(f"Execution Error encountered during pipeline synthesis: {str(e)}")

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Created by Abhiroop 💓</p>", unsafe_allow_html=True)