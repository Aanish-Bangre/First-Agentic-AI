import streamlit as st
from phi.agent import Agent
from phi.model.google import Gemini
from phi.tools.duckduckgo import DuckDuckGo
from google.generativeai import upload_file , get_file
import google.generativeai as genai

import time
from pathlib import Path

import tempfile

from dotenv import load_dotenv
load_dotenv()

import os

API_KEY = os.getenv("GOOGLE_API_KEY")

if API_KEY:
    genai.configure(api_key=API_KEY)

st.set_page_config(
    page_title="Video Summarizer",
    page_icon="📽️",
    layout="wide"
)

st.title("Phidata Multimodel AI Agent")
st.header('Powerd by Gemini')

@st.cache_resource
def initialize_agent():
    return Agent(
        name = "Video Summarizer Agent",
        model = Gemini(id="gemini-2.5-flash"),
        tools = [DuckDuckGo()],
        markdown= True
    )

multimodel_Agent = initialize_agent()

video_file = st.file_uploader(
    "Upload a video file" , type=['mp4', 'mov', 'avi'], help="Upload a video for AI analysis"
)

if video_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix= '.mp4') as temp_video:
        temp_video.write(video_file.read())
        video_path = temp_video.name

    st.video(video_path, format="video/mp4", start_time=0)

    user_query = st.text_area(
        "What insights are you seeking from the video?",
        placeholder="Ask anything about the video content. The AI agent will analyze and gather additional information",
        help="Provide specific questions or insights you want from the video."
    )

    if st.button("Analyze Video", key="analyze_video_button"):
        if not user_query:
            st.warning("Please enter question or insight")

        else:
            try:
                with st.spinner("Processing..."):
                    proccesed_video = upload_file(video_path)
                    while proccesed_video.state.name == "PROCESSING":
                        time.sleep(1)
                        proccesed_video = get_file(proccesed_video.name)

                    analysis_prompt = (
                        f"""
                        Analyze the uploaded video for content and context.
                        Respond to the following query using video insights and supplementary web research:
                        {user_query}

                        Provide a detailed, user-friendly, and actionable response.
                        """
                    )

                    response = multimodel_Agent.run(analysis_prompt, videos = [proccesed_video])

                st.subheader("Analysis Result")
                st.markdown(response.content)

            except Exception as error:
                st.error("An error occured")
            finally:
                Path(video_path).unlink(missing_ok=True)

else:
    st.info("Upload a video file")

st.markdown(
    """
    <style>
    .textArea textarea {
        height: 100px;
    }    
    </style>
    """,
    unsafe_allow_html=True
)
