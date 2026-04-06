"""
Streamlit Chat Interface for Custom LLM Assistant

A ChatGPT-like interface with conversation memory, RAG support, and customizable settings.

Usage:
    streamlit run app.py
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import streamlit as st

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title="Custom AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for ChatGPT-like styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem 0;
        border-bottom: 1px solid #e5e5e5;
    }
    .stChatMessage:last-child {
        border-bottom: none;
    }
    .stChatInputContainer {
        border-top: 1px solid #e5e5e5;
        padding-top: 1rem;
    }
    .main-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 1rem;
    }
    .sidebar-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
    }
    .source-doc {
        background-color: #f5f5f5;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-size: 0.85rem;
        margin-top: 0.5rem;
    }
    div[data-testid="stExpander"] {
        background-color: #f9f9f9;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'rag_enabled' not in st.session_state:
        st.session_state.rag_enabled = False
    
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None
    
    if 'api_endpoint' not in st.session_state:
        st.session_state.api_endpoint = "http://localhost:8000"
    
    if 'model_name' not in st.session_state:
        st.session_state.model_name = "custom_model"
    
    if 'temperature' not in st.session_state:
        st.session_state.temperature = 0.7
    
    if 'max_tokens' not in st.session_state:
        st.session_state.max_tokens = 512
    
    if 'system_prompt' not in st.session_state:
        st.session_state.system_prompt = "You are a helpful AI assistant."
    
    if 'conversation_id' not in st.session_state:
        st.session_state.conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")


def load_rag_pipeline(vectorstore_path: str, top_k: int):
    """Load or initialize the RAG pipeline."""
    try:
        with st.spinner("Loading RAG pipeline..."):
            st.session_state.rag_pipeline = RAGPipeline(
                vectorstore_path=vectorstore_path,
                top_k=top_k
            )
            st.session_state.rag_enabled = True
            st.success("RAG pipeline loaded successfully!")
    except Exception as e:
        st.error(f"Failed to load RAG pipeline: {e}")
        st.session_state.rag_enabled = False


def send_to_llm(messages: List[Dict[str, str]], config: Dict[str, Any]) -> str:
    """
    Send messages to the LLM and get a response.
    
    This function connects to your deployed model (vLLM, Ollama, etc.)
    Adjust based on your deployment setup.
    """
    import requests
    
    endpoint = config.get('api_endpoint', 'http://localhost:8000')
    temperature = config.get('temperature', 0.7)
    max_tokens = config.get('max_tokens', 512)
    
    # vLLM API format
    payload = {
        "prompt": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": 0.9,
        "stream": False
    }
    
    try:
        response = requests.post(
            f"{endpoint}/generate",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json().get('text', 'No response from model')
    except requests.exceptions.ConnectionError:
        # Fallback: Return a mock response for testing without a running model
        return "[Mock Response] I received your message. To get real responses, start your model server with: `python -m vllm.entrypoints.api_server --model ./models/your_model`"
    except Exception as e:
        return f"Error: {str(e)}"


def send_to_llm_with_rag(question: str, rag_pipeline: RAGPipeline, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Send question to RAG pipeline and get response with context.
    """
    return rag_pipeline.query(question, return_sources=True)


def clear_conversation():
    """Clear the current conversation."""
    st.session_state.messages = []
    st.session_state.conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if st.session_state.rag_pipeline:
        st.session_state.rag_pipeline.clear_memory()


def export_conversation():
    """Export conversation as JSON."""
    import json
    return json.dumps(st.session_state.messages, indent=2, ensure_ascii=False)


def sidebar_config():
    """Render sidebar with configuration options."""
    with st.sidebar:
        st.markdown('<p class="sidebar-header">⚙️ Settings</p>', unsafe_allow_html=True)
        
        # API Configuration
        st.session_state.api_endpoint = st.text_input(
            "API Endpoint",
            value=st.session_state.api_endpoint,
            help="URL of your model inference server (vLLM, Ollama, etc.)"
        )
        
        st.session_state.model_name = st.text_input(
            "Model Name",
            value=st.session_state.model_name,
            help="Name/path of your fine-tuned model"
        )
        
        # Generation parameters
        st.session_state.temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=st.session_state.temperature,
            step=0.1,
            help="Higher = more creative, Lower = more focused"
        )
        
        st.session_state.max_tokens = st.slider(
            "Max Tokens",
            min_value=128,
            max_value=2048,
            value=st.session_state.max_tokens,
            step=64,
            help="Maximum length of response"
        )
        
        # System prompt
        st.session_state.system_prompt = st.text_area(
            "System Prompt",
            value=st.session_state.system_prompt,
            height=100,
            help="Instructions that define the assistant's behavior"
        )
        
        st.divider()
        
        # RAG Configuration
        st.markdown('<p class="sidebar-header">📚 RAG Settings</p>', unsafe_allow_html=True)
        
        rag_enabled = st.toggle(
            "Enable RAG",
            value=st.session_state.rag_enabled,
            help="Use Retrieval-Augmented Generation with your documents"
        )
        
        if rag_enabled:
            vectorstore_path = st.text_input(
                "Vectorstore Path",
                value="./vectorstore",
                help="Path to your ChromaDB vectorstore"
            )
            
            top_k = st.slider(
                "Top K Results",
                min_value=1,
                max_value=10,
                value=3,
                help="Number of document chunks to retrieve"
            )
            
            if st.session_state.rag_pipeline is None:
                if st.button("Load RAG Pipeline"):
                    load_rag_pipeline(vectorstore_path, top_k)
            
            st.divider()
            
            # Document ingestion
            st.markdown('<p class="sidebar-header">📄 Ingest Documents</p>', unsafe_allow_html=True)
            
            uploaded_files = st.file_uploader(
                "Upload documents",
                type=['txt', 'md', 'pdf'],
                accept_multiple_files=True,
                help="Upload documents to add to the knowledge base"
            )
            
            if uploaded_files:
                if st.button("Process Uploaded Files"):
                    if st.session_state.rag_pipeline:
                        import tempfile
                        with tempfile.TemporaryDirectory() as tmpdir:
                            for uploaded_file in uploaded_files:
                                file_path = os.path.join(tmpdir, uploaded_file.name)
                                with open(file_path, 'wb') as f:
                                    f.write(uploaded_file.getbuffer())
                            
                            st.session_state.rag_pipeline.ingest_documents(
                                [os.path.join(tmpdir, f.name) for f in uploaded_files]
                            )
                        st.success("Documents processed!")
                    else:
                        st.warning("Please load RAG pipeline first")
        
        st.divider()
        
        # Conversation management
        st.markdown('<p class="sidebar-header">💬 Conversation</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                clear_conversation()
                st.rerun()
        
        with col2:
            if st.button("📥 Export", use_container_width=True):
                json_data = export_conversation()
                st.download_button(
                    label="Download JSON",
                    data=json_data,
                    file_name=f"conversation_{st.session_state.conversation_id}.json",
                    mime="application/json"
                )
        
        # Conversation stats
        if st.session_state.messages:
            st.info(f"Messages: {len(st.session_state.messages)}")


def render_chat():
    """Render the main chat interface."""
    # Header
    st.markdown('<p class="main-header">🤖 Custom AI Assistant</p>', unsafe_allow_html=True)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if message.get("sources"):
                with st.expander("📎 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}:** {source.metadata.get('source', 'Unknown')}")
                        st.markdown(f"> {source.page_content[:200]}...")
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if st.session_state.rag_enabled and st.session_state.rag_pipeline:
                    # Use RAG
                    result = send_to_llm_with_rag(
                        prompt,
                        st.session_state.rag_pipeline,
                        {
                            'temperature': st.session_state.temperature,
                            'max_tokens': st.session_state.max_tokens
                        }
                    )
                    response = result.get('answer', 'No answer generated')
                    sources = result.get('source_documents', [])
                else:
                    # Direct LLM call
                    messages_with_system = [
                        {"role": "system", "content": st.session_state.system_prompt}
                    ] + [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ]
                    
                    response = send_to_llm(
                        messages_with_system,
                        {
                            'api_endpoint': st.session_state.api_endpoint,
                            'temperature': st.session_state.temperature,
                            'max_tokens': st.session_state.max_tokens
                        }
                    )
                    sources = []
                
                st.markdown(response)
                
                # Add assistant message to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources
                })
                
                if sources:
                    st.caption(f"📎 Retrieved {len(sources)} source(s)")


def main():
    """Main application entry point."""
    initialize_session_state()
    sidebar_config()
    render_chat()
    
    # Footer
    st.divider()
    st.caption(
        "Built with Custom LLM Assistant | "
        f"Conversation ID: `{st.session_state.conversation_id}` | "
        f"RAG: {'Enabled' if st.session_state.rag_enabled else 'Disabled'}"
    )


if __name__ == "__main__":
    main()
